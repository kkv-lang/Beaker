"""Train and validate the ESM-2 missense pathogenicity predictor."""

from __future__ import annotations

import argparse
import csv
import random
import time
from itertools import islice
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    average_precision_score,
    matthews_corrcoef,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit
from torch.nn import BCEWithLogitsLoss
from torch.optim import AdamW
from torch.utils.data import DataLoader, TensorDataset
from transformers import EsmTokenizer

from .data_loader import (
    MAX_LENGTH,
    MODEL_NAME,
    create_data_loader,
    load_dataset,
)
from .model import MutationPredictor


def set_seed(seed: int) -> None:
    """Set random seeds for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def split_dataset(
    dataframe: pd.DataFrame,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create train/validation/test splits without sharing a protein."""
    group_column = "protein" if "protein" in dataframe.columns else "wild_type_sequence"
    if group_column not in dataframe.columns:
        raise ValueError("Dataset has no protein or wild-type sequence grouping column.")

    group_split = GroupShuffleSplit(
        n_splits=1, test_size=0.2, random_state=seed
    )
    train_indices, temporary_indices = next(
        group_split.split(dataframe, groups=dataframe[group_column])
    )
    train = dataframe.iloc[train_indices]
    temporary = dataframe.iloc[temporary_indices]
    temporary_split = GroupShuffleSplit(
        n_splits=1, test_size=0.5, random_state=seed
    )
    validation_indices, test_indices = next(
        temporary_split.split(temporary, groups=temporary[group_column])
    )
    validation = temporary.iloc[validation_indices]
    test = temporary.iloc[test_indices]

    for name, split in (
        ("train", train),
        ("validation", validation),
        ("test", test),
    ):
        if split["label"].nunique() < 2:
            raise ValueError(
                f"{name} split does not contain both benign and pathogenic labels."
            )
    return train, validation, test


def calculate_metrics(
    labels: np.ndarray,
    probabilities: np.ndarray,
) -> dict[str, float]:
    """Calculate ROC-AUC, PR-AUC, and Matthews correlation coefficient."""
    if labels.shape != probabilities.shape:
        raise ValueError("Labels and probabilities must have matching shapes.")
    if len(np.unique(labels)) < 2:
        raise ValueError("Validation labels must contain both benign and pathogenic classes.")
    predictions = (probabilities >= 0.5).astype(int)
    return {
        "roc_auc": float(roc_auc_score(labels, probabilities)),
        "pr_auc": float(average_precision_score(labels, probabilities)),
        "mcc": float(matthews_corrcoef(labels, predictions)),
        "accuracy": float(np.mean(labels == predictions)),
    }


@torch.inference_mode()
def precompute_embeddings(
    model: MutationPredictor,
    data_loader: torch.utils.data.DataLoader[Any],
    device: torch.device,
    cache_path: Path,
    checkpoint_interval_seconds: float,
) -> TensorDataset:
    """Encode sequence pairs once and atomically cache preprocessing progress."""
    model.eval()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    feature_batches: list[torch.Tensor] = []
    label_batches: list[torch.Tensor] = []
    processed_batches = 0
    expected_rows = len(data_loader.dataset)
    batch_size = data_loader.batch_size

    if cache_path.is_file():
        cache = torch.load(cache_path, map_location="cpu", weights_only=True)
        if (
            cache["row_count"] != expected_rows
            or cache["batch_size"] != batch_size
        ):
            raise ValueError(
                f"Embedding cache {cache_path} does not match the current dataset."
            )
        feature_batches = cache["feature_batches"]
        label_batches = cache["label_batches"]
        processed_batches = int(cache["processed_batches"])
        print(
            f"Resuming embedding cache from batch {processed_batches} "
            f"of {len(data_loader)}."
        )

    iterator = iter(data_loader)
    if processed_batches:
        iterator = islice(iterator, processed_batches, None)
    last_save = time.monotonic()
    for batch in iterator:
        batch = {key: value.to(device) for key, value in batch.items()}
        wild_type_embedding = model._encode(
            batch["wild_type_input_ids"],
            batch["wild_type_attention_mask"],
            batch["mutation_position"],
        )
        mutated_embedding = model._encode(
            batch["mutated_input_ids"],
            batch["mutated_attention_mask"],
            batch["mutation_position"],
        )
        feature_batches.append(
            torch.cat(
                [
                    wild_type_embedding,
                    mutated_embedding,
                    mutated_embedding - wild_type_embedding,
                ],
                dim=-1,
            ).cpu()
        )
        label_batches.append(batch["label"].cpu())
        processed_batches += 1
        if time.monotonic() - last_save >= checkpoint_interval_seconds:
            _save_embedding_cache(
                cache_path,
                feature_batches,
                label_batches,
                processed_batches,
                expected_rows,
                batch_size,
            )
            last_save = time.monotonic()

    _save_embedding_cache(
        cache_path,
        feature_batches,
        label_batches,
        processed_batches,
        expected_rows,
        batch_size,
    )
    return TensorDataset(
        torch.cat(feature_batches),
        torch.cat(label_batches),
    )


def _save_embedding_cache(
    cache_path: Path,
    feature_batches: list[torch.Tensor],
    label_batches: list[torch.Tensor],
    processed_batches: int,
    row_count: int,
    batch_size: int,
) -> None:
    """Atomically save partial or complete embedding preprocessing."""
    temporary_path = cache_path.with_suffix(".tmp")
    torch.save(
        {
            "feature_batches": feature_batches,
            "label_batches": label_batches,
            "processed_batches": processed_batches,
            "row_count": row_count,
            "batch_size": batch_size,
        },
        temporary_path,
    )
    temporary_path.replace(cache_path)


def create_embedding_loader(
    dataset: TensorDataset,
    batch_size: int,
    shuffle: bool,
) -> DataLoader[Any]:
    """Create a loader for precomputed mutation features."""
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        pin_memory=torch.cuda.is_available(),
    )


def select_test_problems(
    dataframe: pd.DataFrame,
    problem_count: int,
    seed: int,
) -> pd.DataFrame:
    """Select a balanced, deterministic set of held-out problems."""
    if problem_count == 0:
        return dataframe
    if problem_count <= 0 or problem_count % 2:
        raise ValueError("problem_count must be a positive even number.")
    if dataframe["label"].nunique() != 2:
        raise ValueError("Test data must contain both benign and pathogenic labels.")

    per_class = problem_count // 2
    selected = (
        dataframe.groupby("label", sort=True, group_keys=False)
        .sample(n=per_class, random_state=seed)
        .sort_index()
    )
    if len(selected) != problem_count:
        raise ValueError(
            f"Cannot select {problem_count} balanced test problems from "
            f"{len(dataframe)} held-out rows."
        )
    return selected


def train_epoch(
    model: MutationPredictor,
    data_loader: torch.utils.data.DataLoader[Any],
    optimizer: AdamW,
    criterion: BCEWithLogitsLoss,
    device: torch.device,
) -> float:
    """Train for one epoch and return mean loss."""
    model.train()
    running_loss = 0.0
    for batch in data_loader:
        batch = {key: value.to(device) for key, value in batch.items()}
        optimizer.zero_grad(set_to_none=True)
        logits = model(
            wild_type_input_ids=batch["wild_type_input_ids"],
            wild_type_attention_mask=batch["wild_type_attention_mask"],
            mutated_input_ids=batch["mutated_input_ids"],
            mutated_attention_mask=batch["mutated_attention_mask"],
            mutation_position=batch["mutation_position"],
        )
        loss = criterion(logits, batch["label"])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        running_loss += loss.item() * batch["label"].shape[0]
    return running_loss / len(data_loader.dataset)


def train_embedding_epoch(
    model: MutationPredictor,
    data_loader: DataLoader[Any],
    optimizer: AdamW,
    criterion: BCEWithLogitsLoss,
    device: torch.device,
) -> float:
    """Train the classifier head on precomputed ESM-2 features."""
    model.train()
    running_loss = 0.0
    for features, labels in data_loader:
        features = features.to(device)
        labels = labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model.classifier(features).squeeze(-1)
        loss = criterion(logits, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.classifier.parameters(), max_norm=1.0)
        optimizer.step()
        running_loss += loss.item() * labels.shape[0]
    return running_loss / len(data_loader.dataset)


@torch.inference_mode()
def evaluate(
    model: MutationPredictor,
    data_loader: torch.utils.data.DataLoader[Any],
    device: torch.device,
) -> tuple[dict[str, float], float]:
    """Evaluate a model and return metrics plus mean loss."""
    model.eval()
    all_labels: list[torch.Tensor] = []
    all_probabilities: list[torch.Tensor] = []
    running_loss = 0.0
    criterion = BCEWithLogitsLoss()
    for batch in data_loader:
        batch = {key: value.to(device) for key, value in batch.items()}
        logits = model(
            wild_type_input_ids=batch["wild_type_input_ids"],
            wild_type_attention_mask=batch["wild_type_attention_mask"],
            mutated_input_ids=batch["mutated_input_ids"],
            mutated_attention_mask=batch["mutated_attention_mask"],
            mutation_position=batch["mutation_position"],
        )
        loss = criterion(logits, batch["label"])
        running_loss += loss.item() * batch["label"].shape[0]
        all_labels.append(batch["label"].cpu())
        all_probabilities.append(torch.sigmoid(logits).cpu())

    labels = torch.cat(all_labels).numpy()
    probabilities = torch.cat(all_probabilities).numpy()
    metrics = calculate_metrics(labels, probabilities)
    return metrics, running_loss / len(data_loader.dataset)


@torch.inference_mode()
def evaluate_embeddings(
    model: MutationPredictor,
    data_loader: DataLoader[Any],
    device: torch.device,
) -> tuple[dict[str, float], float]:
    """Evaluate the classifier head on precomputed ESM-2 features."""
    model.eval()
    all_labels: list[torch.Tensor] = []
    all_probabilities: list[torch.Tensor] = []
    running_loss = 0.0
    criterion = BCEWithLogitsLoss()
    for features, labels in data_loader:
        features = features.to(device)
        labels = labels.to(device)
        logits = model.classifier(features).squeeze(-1)
        loss = criterion(logits, labels)
        running_loss += loss.item() * labels.shape[0]
        all_labels.append(labels.cpu())
        all_probabilities.append(torch.sigmoid(logits).cpu())

    labels = torch.cat(all_labels).numpy()
    probabilities = torch.cat(all_probabilities).numpy()
    metrics = calculate_metrics(labels, probabilities)
    return metrics, running_loss / len(data_loader.dataset)


def save_checkpoint(
    checkpoint_path: Path,
    model: MutationPredictor,
    optimizer: AdamW,
    epoch: int,
    metrics: dict[str, float],
    batch_index: int,
    epoch_complete: bool,
    rng_state: torch.Tensor,
) -> None:
    """Atomically save a model and optimizer checkpoint."""
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = checkpoint_path.with_suffix(".tmp")
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "model_config": model.get_config(),
            "optimizer_state_dict": optimizer.state_dict(),
            "epoch": epoch,
            "metrics": metrics,
            "batch_index": batch_index,
            "epoch_complete": epoch_complete,
            "rng_state": rng_state,
        },
        temporary_path,
    )
    temporary_path.replace(checkpoint_path)


def train(args: argparse.Namespace) -> None:
    """Run training and save the highest-ROC-AUC checkpoint."""
    set_seed(args.seed)
    device = torch.device(args.device)
    dataframe = load_dataset(args.data_path)
    if args.max_train_samples is not None:
        if args.max_train_samples < args.test_problem_count:
            raise ValueError(
                "--max_train_samples must exceed --test_problem_count."
            )
        dataframe = dataframe.sample(
            n=args.max_train_samples,
            random_state=args.seed,
        ).reset_index(drop=True)
    train_dataframe, validation_dataframe, test_dataframe = split_dataset(
        dataframe, args.seed
    )

    tokenizer = EsmTokenizer.from_pretrained(MODEL_NAME)
    sequence_train_loader = create_data_loader(
        train_dataframe,
        tokenizer,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        max_length=args.max_length,
    )
    sequence_validation_loader = create_data_loader(
        validation_dataframe,
        tokenizer,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        max_length=args.max_length,
    )
    test_problems = select_test_problems(
        test_dataframe,
        args.test_problem_count,
        args.seed,
    )
    sequence_test_loader = create_data_loader(
        test_problems,
        tokenizer,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        max_length=args.max_length,
    )

    model = MutationPredictor(
        model_name=MODEL_NAME,
        mlp_dims=args.mlp_dims,
        dropout=args.dropout,
        freeze_backbone=args.freeze_backbone,
        pooling_mode=args.pooling_mode,
    ).to(device)
    cache_dir = Path(args.embedding_cache_dir)
    print("Precomputing frozen ESM-2 embeddings...")
    train_dataset = precompute_embeddings(
        model,
        sequence_train_loader,
        device,
        cache_dir / "train.pt",
        args.checkpoint_interval_seconds,
    )
    validation_dataset = precompute_embeddings(
        model,
        sequence_validation_loader,
        device,
        cache_dir / "validation.pt",
        args.checkpoint_interval_seconds,
    )
    test_dataset = precompute_embeddings(
        model,
        sequence_test_loader,
        device,
        cache_dir / "test.pt",
        args.checkpoint_interval_seconds,
    )
    train_loader = create_embedding_loader(
        train_dataset, args.batch_size, shuffle=True
    )
    validation_loader = create_embedding_loader(
        validation_dataset, args.batch_size, shuffle=False
    )
    test_loader = create_embedding_loader(
        test_dataset, args.batch_size, shuffle=False
    )
    criterion = BCEWithLogitsLoss()
    optimizer = AdamW(
        model.classifier.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    checkpoint_path = Path(args.checkpoint_path)
    start_epoch = 1
    if args.resume_checkpoint:
        resume_path = Path(args.resume_checkpoint)
        if not resume_path.is_file():
            raise FileNotFoundError(
                f"Resume checkpoint does not exist: {resume_path}"
            )
        checkpoint = torch.load(
            resume_path,
            map_location=device,
            weights_only=True,
        )
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        start_epoch = int(checkpoint["epoch"])
        if checkpoint.get("epoch_complete", True):
            start_epoch += 1
        print(
            f"Resuming from epoch {checkpoint['epoch']} "
            f"at {resume_path}."
        )

    best_accuracy = -float("inf")
    best_roc_auc = -float("inf")
    if checkpoint_path.is_file():
        best_checkpoint = torch.load(
            checkpoint_path, map_location=device, weights_only=True
        )
        best_metrics = best_checkpoint.get("metrics", {})
        best_accuracy = float(best_metrics.get("accuracy", best_accuracy))
        best_roc_auc = float(best_metrics.get("roc_auc", best_roc_auc))

    progress_checkpoint_path = (
        Path(args.progress_checkpoint_path)
        if args.progress_checkpoint_path
        else checkpoint_path.with_name(
            f"{checkpoint_path.stem}.resume{checkpoint_path.suffix}"
        )
    )
    log_path = Path(args.training_log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    training_log_fields = [
        "epoch",
        "train_loss",
        "validation_loss",
        "roc_auc",
        "pr_auc",
        "mcc",
        "accuracy",
    ]
    if not log_path.exists():
        with log_path.open("w", newline="", encoding="utf-8") as log_file:
            csv.DictWriter(
                log_file,
                fieldnames=training_log_fields,
                lineterminator="\n",
            ).writeheader()

    target_reached = False
    deadline = (
        time.monotonic() + args.training_minutes * 60
        if args.training_minutes > 0
        else None
    )
    epoch = start_epoch
    while epoch <= args.epochs or (
        deadline is not None and time.monotonic() < deadline
    ):
        train_loss = train_embedding_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            device,
        )
        validation_metrics, validation_loss = evaluate_embeddings(
            model, validation_loader, device
        )
        print(
            f"Epoch {epoch}/{args.epochs} "
            f"train_loss={train_loss:.4f} "
            f"validation_loss={validation_loss:.4f} "
            f"ROC-AUC={validation_metrics['roc_auc']:.4f} "
            f"PR-AUC={validation_metrics['pr_auc']:.4f} "
            f"MCC={validation_metrics['mcc']:.4f} "
            f"accuracy={validation_metrics['accuracy']:.1%}"
        )
        with log_path.open("a", newline="", encoding="utf-8") as log_file:
            writer = csv.DictWriter(
                log_file,
                fieldnames=training_log_fields,
                lineterminator="\n",
            )
            writer.writerow(
                {
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "validation_loss": validation_loss,
                    **validation_metrics,
                }
            )
        if (
            validation_metrics["accuracy"] > best_accuracy
            or (
                validation_metrics["accuracy"] == best_accuracy
                and validation_metrics["roc_auc"] > best_roc_auc
            )
        ):
            best_accuracy = validation_metrics["accuracy"]
            best_roc_auc = validation_metrics["roc_auc"]
            save_checkpoint(
                checkpoint_path,
                model,
                optimizer,
                epoch,
                validation_metrics,
                batch_index=0,
                epoch_complete=True,
                rng_state=torch.random.get_rng_state(),
            )
        save_checkpoint(
            progress_checkpoint_path,
            model,
            optimizer,
            epoch,
            validation_metrics,
            batch_index=0,
            epoch_complete=True,
            rng_state=torch.random.get_rng_state(),
        )
        if deadline is not None and time.monotonic() >= deadline:
            target_reached = True
            print(
                f"Training duration reached after epoch {epoch}."
            )
            break
        if (
            deadline is None
            and validation_metrics["accuracy"] >= args.validation_accuracy_target
        ):
            target_reached = True
            print(
                f"Training gate reached: "
                f"validation_accuracy={validation_metrics['accuracy']:.1%}."
            )
            break
        epoch += 1

    if not target_reached:
        if deadline is not None and time.monotonic() >= deadline:
            target_reached = True
    if not target_reached:
        raise RuntimeError(
            "Training stopped before reaching validation accuracy "
            f"{args.validation_accuracy_target:.1%}. "
            "The held-out test was not run."
        )

    checkpoint = torch.load(
        checkpoint_path, map_location=device, weights_only=True
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    test_metrics, test_loss = evaluate_embeddings(model, test_loader, device)
    print(
        f"Best checkpoint test_loss={test_loss:.4f} "
        f"ROC-AUC={test_metrics['roc_auc']:.4f} "
        f"PR-AUC={test_metrics['pr_auc']:.4f} "
        f"MCC={test_metrics['mcc']:.4f}"
    )
    test_description = (
        "all test rows"
        if args.test_problem_count == 0
        else f"{args.test_problem_count} problems"
    )
    print(
        f"Initial held-out test: {test_description}, "
        f"accuracy={test_metrics['accuracy']:.1%}, "
        f"target={args.accuracy_target:.1%}"
    )
    if test_metrics["accuracy"] < args.accuracy_target:
        raise RuntimeError(
            "The held-out test did not reach the requested accuracy target."
        )


def build_parser() -> argparse.ArgumentParser:
    """Build command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data_path",
        default="data/ProteinGym/downloads/clinical_ProteinGym_substitutions",
    )
    parser.add_argument("--checkpoint_path", default="checkpoints/mutation_predictor.pt")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--learning_rate", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-2)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--mlp_dims", type=int, nargs="+", default=[512, 128])
    parser.add_argument(
        "--pooling_mode",
        choices=("mean", "mutation"),
        default="mean",
        help="mean uses ESM-2 sequence pooling; mutation uses the mutation-site embedding",
    )
    parser.add_argument("--max_length", type=int, default=MAX_LENGTH)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument(
        "--max_train_samples",
        type=int,
        default=5000,
        help="ProteinGym rows sampled before splitting; use 0 for all rows.",
    )
    parser.add_argument(
        "--test_problem_count",
        type=int,
        default=0,
        help="Held-out problems to test; 0 evaluates every test row.",
    )
    parser.add_argument(
        "--validation_accuracy_target",
        type=float,
        default=0.75,
    )
    parser.add_argument("--accuracy_target", type=float, default=0.75)
    parser.add_argument(
        "--resume_checkpoint",
        default=None,
        help="Checkpoint to resume from, including optimizer state.",
    )
    parser.add_argument(
        "--training_log_path",
        default="checkpoints/training_loss.csv",
    )
    parser.add_argument(
        "--embedding_cache_dir",
        default="checkpoints/embeddings",
    )
    parser.add_argument(
        "--checkpoint_interval_seconds",
        type=float,
        default=120.0,
    )
    parser.add_argument(
        "--progress_checkpoint_path",
        default=None,
        help="Separate latest-state checkpoint; defaults beside the best checkpoint.",
    )
    parser.add_argument(
        "--training_minutes",
        type=float,
        default=0,
        help="Train for this many minutes, then evaluate the best validation checkpoint.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument(
        "--freeze_backbone",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    return parser


def main() -> None:
    """CLI entry point."""
    args = build_parser().parse_args()
    if args.max_train_samples == 0:
        args.max_train_samples = None
    train(args)


if __name__ == "__main__":
    main()