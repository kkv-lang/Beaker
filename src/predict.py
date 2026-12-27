"""Standalone inference for human protein missense mutations."""

from __future__ import annotations

import argparse
import json
from io import StringIO
from pathlib import Path

import torch
from Bio import SeqIO
from transformers import EsmTokenizer

from .data_loader import (
    AMINO_ACIDS,
    MAX_LENGTH,
    MUTATION_RE,
    tokenize_sequence_pair,
)
from .model import MutationPredictor


def read_fasta_sequence(fasta_source: str) -> str:
    """Read a FASTA file/content or return a raw amino-acid sequence."""
    path = Path(fasta_source)
    if path.is_file():
        sequence = str(SeqIO.read(path, "fasta").seq)
    elif fasta_source.lstrip().startswith(">"):
        sequence = str(SeqIO.read(StringIO(fasta_source), "fasta").seq)
    else:
        sequence = fasta_source.strip()

    sequence = sequence.upper()
    if not sequence or set(sequence) - AMINO_ACIDS:
        raise ValueError("FASTA sequence contains invalid or empty amino acids.")
    return sequence


def apply_mutation(wild_type_sequence: str, mutation: str) -> tuple[str, int]:
    """Apply an HGVS-like mutation and return the mutated sequence and position."""
    match = MUTATION_RE.fullmatch(mutation.strip())
    if match is None:
        raise ValueError(
            f"Invalid mutation {mutation!r}; expected a string like 'A123V'."
        )
    original, position_text, altered = match.groups()
    position = int(position_text)
    if position > len(wild_type_sequence):
        raise ValueError(
            f"Mutation position {position} exceeds sequence length "
            f"{len(wild_type_sequence)}."
        )
    sequence_original = wild_type_sequence[position - 1]
    if sequence_original != original:
        raise ValueError(
            f"Mutation {mutation} conflicts with sequence residue "
            f"{sequence_original} at position {position}."
        )
    mutated_sequence = (
        wild_type_sequence[: position - 1]
        + altered
        + wild_type_sequence[position:]
    )
    return mutated_sequence, position


def predict_pathogenicity(
    wild_type_fasta: str,
    mutation: str,
    checkpoint_path: str | Path,
    device: str = "cpu",
) -> float:
    """Predict pathogenicity for a wild-type FASTA sequence and mutation."""
    wild_type_sequence = read_fasta_sequence(wild_type_fasta)
    mutated_sequence, mutation_position = apply_mutation(
        wild_type_sequence, mutation
    )
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint does not exist: {checkpoint_path}")

    torch_device = torch.device(device)
    checkpoint = torch.load(
        checkpoint_path, map_location=torch_device, weights_only=True
    )
    model = MutationPredictor(**checkpoint["model_config"]).to(torch_device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    tokenizer = EsmTokenizer.from_pretrained(model.model_name)
    tokens = tokenize_sequence_pair(
        wild_type_sequence,
        mutated_sequence,
        mutation_position,
        tokenizer,
        max_length=MAX_LENGTH,
    )
    batch = {
        key: value.unsqueeze(0).to(torch_device)
        for key, value in tokens.items()
        if isinstance(value, torch.Tensor)
    }
    mutation_position_tensor = torch.tensor(
        [tokens["mutation_position"]], dtype=torch.long, device=torch_device
    )
    with torch.inference_mode():
        probability = model.predict_proba(
            wild_type_input_ids=batch["wild_type_input_ids"],
            wild_type_attention_mask=batch["wild_type_attention_mask"],
            mutated_input_ids=batch["mutated_input_ids"],
            mutated_attention_mask=batch["mutated_attention_mask"],
            mutation_position=mutation_position_tensor,
        )
    return float(probability.item())


def build_parser() -> argparse.ArgumentParser:
    """Build command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fasta", required=True, help="FASTA file/content or raw sequence")
    parser.add_argument("--mutation", required=True, help="Missense mutation, e.g. A123V")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    return parser


def main() -> None:
    """CLI entry point."""
    args = build_parser().parse_args()
    score = predict_pathogenicity(
        args.fasta,
        args.mutation,
        args.checkpoint,
        args.device,
    )
    print(json.dumps({"pathogenicity_score": score}))


if __name__ == "__main__":
    main()