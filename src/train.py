"""Train and validate the ESM-2 missense pathogenicity predictor."""

from __future__ import annotations

import argparse
import csv
import random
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
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from torch.nn import BCEWithLogitsLoss
from torch.optim import AdamW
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
    """Create train/validation/test splits, grouping by protein where possible."""
    if "protein" in dataframe.columns:
        group_split = GroupShuffleSplit(
            n_splits=1, test_size=0.2, random_state=seed
        )
        train_indices, temporary_indices = next(
            group_split.split(dataframe, groups=dataframe["protein"])
        )
        train = dataframe.iloc[train_indices]
        temporary = dataframe.iloc[temporary_indices]
        temporary_split = GroupShuffleSplit(
            n_splits=1, test_size=0.5, random_state=seed
        )
        validation_indices, test_indices = next(
            temporary_split.split(temporary, groups=temporary["protein"])
        )
        return (
            train,
            temporary.iloc[validation_indices],
            temporary.iloc[test_indices],
        )

    train, temporary = train_test_split(
        dataframe,
        test_size=0.2,
        random_state=seed,
        stratify=dataframe["label"],
    )
    validation, test = train_test_split(
        temporary,
        test_size=0.5,
        random_state=seed,
        stratify=temporary["label"],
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


def select_test_problems(
    dataframe: pd.DataFrame,
    problem_count: int,
    seed: int,
) -> pd.DataFrame:
    """Select a balanced, deterministic set of held-out problems."""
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


def save_checkpoint(
    checkpoint_path: Path,
    model: MutationPredictor,
    optimizer: AdamW,
    epoch: int,
    metrics: dict[str, float],
) -> None:
    """Atomically save the best model checkpoint."""
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = checkpoint_path.with_suffix(".tmp")
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "model_config": model.get_config(),
            "optimizer_state_dict": optimizer.state_dict(),
            "epoch": epoch,
            "metrics": metrics,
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
    train_loader = create_data_loader(
        train_dataframe,
        tokenizer,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        max_length=args.max_length,
    )
    validation_loader = create_data_loader(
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
    test_loader = create_data_loader(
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
    criterion = BCEWithLogitsLoss()
    optimizer = AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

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
        start_epoch = int(checkpoint["epoch"]) + 1
        print(
            f"Resuming from epoch {checkpoint['epoch']} "
            f"at {resume_path}."
        )

    best_roc_auc = -float("inf")
    checkpoint_path = Path(args.checkpoint_path)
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
    with log_path.open("w", newline="", encoding="utf-8") as log_file:
        csv.DictWriter(log_file, fieldnames=training_log_fields).writeheader()

    target_reached = False
    for epoch in range(start_epoch, args.epochs + 1):
        train_loss = train_epoch(
            model, train_loader, optimizer, criterion, device
        )
        validation_metrics, validation_loss = evaluate(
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
            writer = csv.DictWriter(log_file, fieldnames=training_log_fields)
            writer.writerow(
                {
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "validation_loss": validation_loss,
                    **validation_metrics,
                }
            )
        if validation_metrics["roc_auc"] > best_roc_auc:
            best_roc_auc = validation_metrics["roc_auc"]
            save_checkpoint(
                checkpoint_path,
                model,
                optimizer,
                epoch,
                validation_metrics,
            )
        loss_gate = args.target_loss_min <= train_loss <= args.target_loss_max
        accuracy_gate = (
            validation_metrics["accuracy"] > args.validation_accuracy_target
        )
        if loss_gate and accuracy_gate:
            target_reached = True
            print(
                f"Training gate reached: loss={train_loss:.4f}, "
                f"validation_accuracy={validation_metrics['accuracy']:.1%}."
            )
            break

    if not target_reached:
        raise RuntimeError(
            "Training stopped before reaching both the requested epoch-loss range "
            f"{args.target_loss_min}-{args.target_loss_max} and validation "
            f"accuracy > {args.validation_accuracy_target:.1%}. "
            "The held-out test was not run."
        )

    checkpoint = torch.load(
        checkpoint_path, map_location=device, weights_only=True
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    test_metrics, test_loss = evaluate(model, test_loader, device)
    print(
        f"Best checkpoint test_loss={test_loss:.4f} "
        f"ROC-AUC={test_metrics['roc_auc']:.4f} "
        f"PR-AUC={test_metrics['pr_auc']:.4f} "
        f"MCC={test_metrics['mcc']:.4f}"
    )
    print(
        f"Initial held-out test: {args.test_problem_count} problems, "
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
    parser.add_argument("--test_problem_count", type=int, default=30)
    parser.add_argument("--target_loss_min", type=float, default=0.5)
    parser.add_argument("--target_loss_max", type=float, default=0.6)
    parser.add_argument(
        "--validation_accuracy_target",
        type=float,
        default=0.85,
    )
    parser.add_argument("--accuracy_target", type=float, default=0.90)
    parser.add_argument(
        "--resume_checkpoint",
        default=None,
        help="Checkpoint to resume from, including optimizer state.",
    )
    parser.add_argument(
        "--training_log_path",
        default="checkpoints/training_loss.csv",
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