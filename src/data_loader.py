"""Data loading and tokenization for protein missense mutations."""

from __future__ import annotations

import re
from functools import partial
from pathlib import Path
from typing import Any, Callable

import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import PreTrainedTokenizerBase

MODEL_NAME = "facebook/esm2_t6_8M_UR50D"
MAX_LENGTH = 512
AMINO_ACIDS = frozenset("ACDEFGHIKLMNPQRSTVWY")
MUTATION_RE = re.compile(r"^([A-Z])([1-9][0-9]*)([A-Z])$")


def parse_mutation(mutation: str) -> tuple[str, int, str]:
    """Parse an HGVS-like missense mutation such as ``A123V``."""
    match = MUTATION_RE.fullmatch(mutation.strip())
    if match is None:
        raise ValueError(
            f"Invalid mutation {mutation!r}; expected a string like 'A123V'."
        )
    wild_type, position, altered = match.groups()
    return wild_type, int(position), altered


def normalize_label(value: Any) -> int:
    """Convert a binary label or ProteinGym label string to 0/1."""
    if isinstance(value, str):
        normalized = value.strip().lower()
        mapping = {
            "0": 0,
            "1": 1,
            "benign": 0,
            "likely benign": 0,
            "pathogenic": 1,
            "likely pathogenic": 1,
        }
        if normalized not in mapping:
            raise ValueError(f"Unsupported label {value!r}.")
        return mapping[normalized]
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)) and value in (0, 1):
        return int(value)
    raise ValueError(f"Label must be binary, received {value!r}.")


def _validate_sequences(
    wild_type_sequence: str,
    mutated_sequence: str,
    mutation_position: int,
) -> None:
    """Validate a single-residue sequence pair."""
    wild_type_sequence = wild_type_sequence.upper()
    mutated_sequence = mutated_sequence.upper()
    if not wild_type_sequence or not mutated_sequence:
        raise ValueError("Sequences cannot be empty.")
    if set(wild_type_sequence) - AMINO_ACIDS or set(mutated_sequence) - AMINO_ACIDS:
        raise ValueError("Sequences contain unsupported amino-acid characters.")
    if len(wild_type_sequence) != len(mutated_sequence):
        raise ValueError("Wild-type and mutated sequences must have equal lengths.")
    if not 1 <= mutation_position <= len(wild_type_sequence):
        raise ValueError(
            f"Mutation position {mutation_position} is outside a "
            f"{len(wild_type_sequence)}-residue sequence."
        )
    differences = [
        index
        for index, (wild_type, mutated) in enumerate(
            zip(wild_type_sequence, mutated_sequence), start=1
        )
        if wild_type != mutated
    ]
    if differences != [mutation_position]:
        raise ValueError(
            "The sequence pair must differ at exactly the supplied mutation position."
        )


def _normalize_dataframe(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Validate and normalize a generic mutation dataframe."""
    required = {
        "wild_type_sequence",
        "mutated_sequence",
        "mutation_position",
        "label",
    }
    missing = required - set(dataframe.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")

    normalized = dataframe.copy()
    normalized["wild_type_sequence"] = normalized["wild_type_sequence"].astype(
        str
    ).str.strip().str.upper()
    normalized["mutated_sequence"] = normalized["mutated_sequence"].astype(
        str
    ).str.strip().str.upper()
    normalized["mutation_position"] = pd.to_numeric(
        normalized["mutation_position"], errors="raise"
    ).astype(int)
    normalized["label"] = normalized["label"].map(normalize_label)

    for row_number, row in normalized.iterrows():
        try:
            _validate_sequences(
                row["wild_type_sequence"],
                row["mutated_sequence"],
                int(row["mutation_position"]),
            )
        except ValueError as error:
            raise ValueError(f"Invalid dataset row {row_number}: {error}") from error
    return normalized


def load_dataset_csv(csv_path: str | Path) -> pd.DataFrame:
    """Load a generic CSV with the four required mutation columns."""
    dataframe = pd.read_csv(csv_path)
    return _normalize_dataframe(dataframe)


def load_proteingym_clinical(data_path: str | Path) -> pd.DataFrame:
    """Load ProteinGym clinical substitution CSVs and normalize their schema."""
    path = Path(data_path)
    if path.is_dir():
        csv_paths = sorted(path.glob("*.csv"))
    elif path.is_file() and path.suffix.lower() == ".csv":
        csv_paths = [path]
    else:
        raise FileNotFoundError(f"ProteinGym data path does not exist: {path}")
    if not csv_paths:
        raise ValueError(f"No ProteinGym CSV files found in {path}.")

    frames = [pd.read_csv(csv_path) for csv_path in csv_paths]
    dataframe = pd.concat(frames, ignore_index=True)
    required = {
        "protein_sequence",
        "mutated_sequence",
        "mutant",
        "DMS_bin_score",
    }
    missing = required - set(dataframe.columns)
    if missing:
        raise ValueError(
            f"ProteinGym data is missing required columns: {sorted(missing)}"
        )

    mutation_positions: list[int] = []
    mutation_residues: list[str] = []
    for mutation in dataframe["mutant"]:
        wild_type, position, altered = parse_mutation(str(mutation))
        mutation_positions.append(position)
        mutation_residues.append(f"{wild_type}{altered}")

    normalized = pd.DataFrame(
        {
            "wild_type_sequence": dataframe["protein_sequence"],
            "mutated_sequence": dataframe["mutated_sequence"],
            "mutation_position": mutation_positions,
            "label": dataframe["DMS_bin_score"],
        }
    )
    if "protein" in dataframe.columns:
        normalized["protein"] = dataframe["protein"]
    normalized = _normalize_dataframe(normalized)

    for row_number, (row, mutation_residue) in enumerate(
        zip(normalized.itertuples(index=False), mutation_residues)
    ):
        wild_type, altered = mutation_residue[0], mutation_residue[1]
        sequence_wild_type = row.wild_type_sequence[row.mutation_position - 1]
        sequence_altered = row.mutated_sequence[row.mutation_position - 1]
        if sequence_wild_type != wild_type or sequence_altered != altered:
            raise ValueError(
                f"ProteinGym mutation mismatch at row {row_number}: "
                f"{mutation_residue} does not match sequences."
            )
    return normalized


def load_dataset(data_path: str | Path) -> pd.DataFrame:
    """Load a generic mutation CSV or a ProteinGym clinical directory."""
    path = Path(data_path)
    if path.is_dir():
        return load_proteingym_clinical(path)
    dataframe = pd.read_csv(path)
    if {"protein_sequence", "mutant", "DMS_bin_score"} <= set(dataframe.columns):
        return load_proteingym_clinical(path)
    return _normalize_dataframe(dataframe)


def truncate_around_mutation(
    sequence: str,
    mutation_position: int,
    max_sequence_length: int,
) -> tuple[str, int]:
    """Truncate to a mutation-centered window and return its adjusted position."""
    if max_sequence_length <= 0:
        raise ValueError("max_sequence_length must be positive.")
    if len(sequence) <= max_sequence_length:
        return sequence, mutation_position

    position_zero_based = mutation_position - 1
    left_context = max_sequence_length // 2
    start = position_zero_based - left_context
    start = max(0, min(start, len(sequence) - max_sequence_length))
    truncated = sequence[start : start + max_sequence_length]
    adjusted_position = mutation_position - start
    return truncated, adjusted_position


def tokenize_sequence_pair(
    wild_type_sequence: str,
    mutated_sequence: str,
    mutation_position: int,
    tokenizer: PreTrainedTokenizerBase,
    max_length: int = MAX_LENGTH,
) -> dict[str, torch.Tensor | int]:
    """Tokenize a mutation pair with mutation-centered truncation."""
    if max_length < 3:
        raise ValueError("max_length must allow for a sequence and two special tokens.")
    _validate_sequences(
        wild_type_sequence,
        mutated_sequence,
        mutation_position,
    )

    special_tokens = tokenizer.num_special_tokens_to_add(pair=False)
    content_length = max_length - special_tokens
    wild_type_window, adjusted_position = truncate_around_mutation(
        wild_type_sequence, mutation_position, content_length
    )
    mutated_window, mutated_adjusted_position = truncate_around_mutation(
        mutated_sequence, mutation_position, content_length
    )
    if adjusted_position != mutated_adjusted_position:
        raise RuntimeError("Mutation positions diverged during sequence truncation.")

    wild_type_tokens = tokenizer(
        wild_type_window,
        add_special_tokens=True,
        truncation=False,
        padding=False,
        return_tensors="pt",
    )
    mutated_tokens = tokenizer(
        mutated_window,
        add_special_tokens=True,
        truncation=False,
        padding=False,
        return_tensors="pt",
    )
    return {
        "wild_type_input_ids": wild_type_tokens["input_ids"].squeeze(0),
        "wild_type_attention_mask": wild_type_tokens["attention_mask"].squeeze(0),
        "mutated_input_ids": mutated_tokens["input_ids"].squeeze(0),
        "mutated_attention_mask": mutated_tokens["attention_mask"].squeeze(0),
        "mutation_position": adjusted_position,
    }


class MutationDataset(Dataset[dict[str, torch.Tensor | int]]):
    """PyTorch dataset for tokenized wild-type/mutated sequence pairs."""

    def __init__(
        self,
        dataframe: pd.DataFrame,
        tokenizer: PreTrainedTokenizerBase,
        max_length: int = MAX_LENGTH,
    ) -> None:
        self.dataframe = _normalize_dataframe(dataframe)
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.dataframe)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | int]:
        row = self.dataframe.iloc[index]
        tokens = tokenize_sequence_pair(
            wild_type_sequence=row["wild_type_sequence"],
            mutated_sequence=row["mutated_sequence"],
            mutation_position=int(row["mutation_position"]),
            tokenizer=self.tokenizer,
            max_length=self.max_length,
        )
        tokens["label"] = torch.tensor(float(row["label"]), dtype=torch.float32)
        return tokens


def _collate_mutation_batch(
    features: list[dict[str, torch.Tensor | int]],
    tokenizer: PreTrainedTokenizerBase,
) -> dict[str, torch.Tensor]:
    """Pad one batch and preserve mutation positions."""
    wild_type_tokens = [
        {
            "input_ids": feature["wild_type_input_ids"],
            "attention_mask": feature["wild_type_attention_mask"],
        }
        for feature in features
    ]
    mutated_tokens = [
        {
            "input_ids": feature["mutated_input_ids"],
            "attention_mask": feature["mutated_attention_mask"],
        }
        for feature in features
    ]
    wild_type_padded = tokenizer.pad(wild_type_tokens, padding=True, return_tensors="pt")
    mutated_padded = tokenizer.pad(mutated_tokens, padding=True, return_tensors="pt")
    return {
        "wild_type_input_ids": wild_type_padded["input_ids"],
        "wild_type_attention_mask": wild_type_padded["attention_mask"],
        "mutated_input_ids": mutated_padded["input_ids"],
        "mutated_attention_mask": mutated_padded["attention_mask"],
        "mutation_position": torch.tensor(
            [feature["mutation_position"] for feature in features], dtype=torch.long
        ),
        "label": torch.stack([feature["label"] for feature in features]),
    }


def create_data_loader(
    dataframe: pd.DataFrame,
    tokenizer: PreTrainedTokenizerBase,
    batch_size: int,
    shuffle: bool,
    num_workers: int = 0,
    max_length: int = MAX_LENGTH,
) -> DataLoader[dict[str, torch.Tensor]]:
    """Create a padded DataLoader for mutation sequence pairs."""
    dataset = MutationDataset(dataframe, tokenizer, max_length=max_length)
    collate_fn: Callable[..., dict[str, torch.Tensor]] = partial(
        _collate_mutation_batch, tokenizer=tokenizer
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=torch.cuda.is_available(),
    )
