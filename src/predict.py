"""Structured ESM-2 inference for protein sequence variants."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from io import StringIO
from pathlib import Path

import torch
from Bio import SeqIO
from Bio.Align import PairwiseAligner
from transformers import EsmTokenizer

from .data_loader import (
    AMINO_ACIDS,
    MAX_LENGTH,
    parse_mutation,
    tokenize_sequence_pair,
)
from .model import MutationPredictor


def normalize_sequence(sequence: str) -> str:
    """Normalize and validate an amino-acid sequence."""
    normalized = sequence.strip().upper()
    if not normalized or set(normalized) - AMINO_ACIDS:
        raise ValueError("Sequence contains invalid or empty amino acids.")
    return normalized


def read_fasta_sequence(sequence_source: str) -> str:
    """Read one FASTA file/content or a raw amino-acid sequence."""
    if sequence_source.lstrip().startswith(">"):
        sequence = str(SeqIO.read(StringIO(sequence_source), "fasta").seq)
    elif "\n" not in sequence_source and len(sequence_source) < 240 and Path(
        sequence_source
    ).is_file():
        sequence = str(SeqIO.read(sequence_source, "fasta").seq)
    else:
        sequence = sequence_source
    return normalize_sequence(sequence)


def read_fasta_records(fasta_source: str) -> list[tuple[str, str]]:
    """Read named candidate sequences from a multi-record FASTA file/content."""
    path = Path(fasta_source)
    if path.is_file():
        records = list(SeqIO.parse(path, "fasta"))
    elif fasta_source.lstrip().startswith(">"):
        records = list(SeqIO.parse(StringIO(fasta_source), "fasta"))
    else:
        raise ValueError("Batch candidates must be provided as a FASTA file or text.")
    if not records:
        raise ValueError("Candidate FASTA contains no records.")
    return [(record.id, normalize_sequence(str(record.seq))) for record in records]


def apply_mutation(wild_type_sequence: str, mutation: str) -> tuple[str, int]:
    """Apply a one-based missense substitution to a wild-type sequence."""
    wild_type_sequence = normalize_sequence(wild_type_sequence)
    original, position, altered = parse_mutation(mutation)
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


def compare_sequences(
    wild_type_sequence: str,
    candidate_sequence: str,
) -> dict[str, object]:
    """Describe substitutions, insertions, and deletions against a reference."""
    wild_type_sequence = normalize_sequence(wild_type_sequence)
    candidate_sequence = normalize_sequence(candidate_sequence)
    if wild_type_sequence == candidate_sequence:
        changes: list[dict[str, object]] = []
        change_type = "identical"
    else:
        aligner = PairwiseAligner()
        aligner.mode = "global"
        aligner.match_score = 2
        aligner.mismatch_score = -1
        aligner.open_gap_score = -3
        aligner.extend_gap_score = -0.5
        alignment = aligner.align(
            wild_type_sequence, candidate_sequence
        )[0]
        coordinates = alignment.coordinates
        changes = []
        for segment in range(coordinates.shape[1] - 1):
            wt_start = int(coordinates[0, segment])
            wt_end = int(coordinates[0, segment + 1])
            candidate_start = int(coordinates[1, segment])
            candidate_end = int(coordinates[1, segment + 1])
            wt_length = wt_end - wt_start
            candidate_length = candidate_end - candidate_start
            if wt_length == candidate_length:
                for offset in range(wt_length):
                    wt_residue = wild_type_sequence[wt_start + offset]
                    candidate_residue = candidate_sequence[
                        candidate_start + offset
                    ]
                    if wt_residue != candidate_residue:
                        changes.append(
                            {
                                "type": "substitution",
                                "position": wt_start + offset + 1,
                                "wild_type": wt_residue,
                                "candidate": candidate_residue,
                            }
                        )
            elif wt_length and not candidate_length:
                changes.append(
                    {
                        "type": "deletion",
                        "position": wt_start + 1,
                        "wild_type": wild_type_sequence[wt_start:wt_end],
                    }
                )
            elif candidate_length and not wt_length:
                changes.append(
                    {
                        "type": "insertion",
                        "after_position": wt_start,
                        "candidate": candidate_sequence[
                            candidate_start:candidate_end
                        ],
                    }
                )
            else:
                changes.append(
                    {
                        "type": "replacement",
                        "wild_type_range": [wt_start + 1, wt_end],
                        "candidate_range": [
                            candidate_start + 1,
                            candidate_end,
                        ],
                        "wild_type": wild_type_sequence[wt_start:wt_end],
                        "candidate": candidate_sequence[
                            candidate_start:candidate_end
                        ],
                    }
                )

        change_types = {str(change["type"]) for change in changes}
        if change_types == {"substitution"}:
            change_type = (
                "substitution" if len(changes) == 1 else "multiple_substitutions"
            )
        elif change_types == {"insertion"}:
            change_type = "insertion" if len(changes) == 1 else "multiple_insertions"
        elif change_types == {"deletion"}:
            change_type = "deletion" if len(changes) == 1 else "multiple_deletions"
        else:
            change_type = "complex"

    return {
        "is_wildtype": wild_type_sequence == candidate_sequence,
        "wt_len": len(wild_type_sequence),
        "mut_len": len(candidate_sequence),
        "length_change": len(candidate_sequence) - len(wild_type_sequence),
        "change_type": change_type,
        "changes": changes,
    }


class ProteinVariantPredictor:
    """Load a trained checkpoint and score one or more candidate sequences."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        device: str = "cpu",
        classification_threshold: float = 0.5,
    ) -> None:
        if not 0 <= classification_threshold <= 1:
            raise ValueError("classification_threshold must be in [0, 1].")
        checkpoint_path = Path(checkpoint_path)
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"Checkpoint does not exist: {checkpoint_path}")

        self.device = torch.device(device)
        checkpoint = torch.load(
            checkpoint_path, map_location=self.device, weights_only=True
        )
        self.model = MutationPredictor(**checkpoint["model_config"]).to(self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()
        self.tokenizer = EsmTokenizer.from_pretrained(self.model.model_name)
        self.classification_threshold = classification_threshold
        special_tokens = self.tokenizer.num_special_tokens_to_add(pair=False)
        self.chunk_size = min(
            MAX_LENGTH - special_tokens,
            self.model.encoder.config.max_position_embeddings - special_tokens,
        )
        if self.chunk_size <= 0:
            raise ValueError("ESM-2 configuration cannot fit sequence residues.")
        self._embedding_cache: dict[str, torch.Tensor] = {}

    def _sequence_embedding(self, sequence: str) -> torch.Tensor:
        """Mean-pool residue embeddings over chunks covering the full sequence."""
        cached = self._embedding_cache.get(sequence)
        if cached is not None:
            return cached

        embedding_sum: torch.Tensor | None = None
        residue_count = 0
        with torch.inference_mode():
            for start in range(0, len(sequence), self.chunk_size):
                chunk = sequence[start : start + self.chunk_size]
                tokens = self.tokenizer(
                    chunk,
                    add_special_tokens=True,
                    truncation=False,
                    padding=False,
                    return_tensors="pt",
                )
                input_ids = tokens["input_ids"].to(self.device)
                attention_mask = tokens["attention_mask"].to(self.device)
                outputs = self.model.encoder(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    return_dict=True,
                )
                residue_embeddings = outputs.last_hidden_state[
                    0, 1 : 1 + len(chunk)
                ]
                chunk_sum = residue_embeddings.sum(dim=0)
                embedding_sum = (
                    chunk_sum if embedding_sum is None else embedding_sum + chunk_sum
                )
                residue_count += len(chunk)

        if embedding_sum is None or residue_count == 0:
            raise RuntimeError("Could not compute an embedding for the sequence.")
        embedding = embedding_sum / residue_count
        self._embedding_cache[sequence] = embedding
        return embedding

    def _classify_single_substitution(
        self,
        wild_type_sequence: str,
        candidate_sequence: str,
    ) -> float:
        differences = [
            index
            for index, (wild_type, candidate) in enumerate(
                zip(wild_type_sequence, candidate_sequence), start=1
            )
            if wild_type != candidate
        ]
        if (
            len(wild_type_sequence) != len(candidate_sequence)
            or len(differences) != 1
        ):
            raise ValueError(
                "The classification checkpoint supports single substitutions only."
            )
        tokens = tokenize_sequence_pair(
            wild_type_sequence,
            candidate_sequence,
            differences[0],
            self.tokenizer,
            max_length=MAX_LENGTH,
        )
        batch = {
            key: value.unsqueeze(0).to(self.device)
            for key, value in tokens.items()
            if isinstance(value, torch.Tensor)
        }
        mutation_position = torch.tensor(
            [tokens["mutation_position"]], dtype=torch.long, device=self.device
        )
        with torch.inference_mode():
            probability = self.model.predict_proba(
                wild_type_input_ids=batch["wild_type_input_ids"],
                wild_type_attention_mask=batch["wild_type_attention_mask"],
                mutated_input_ids=batch["mutated_input_ids"],
                mutated_attention_mask=batch["mutated_attention_mask"],
                mutation_position=mutation_position,
            )
        return float(probability.item())

    def predict_candidate(
        self,
        candidate_sequence: str,
        wild_type_sequence: str | None = None,
    ) -> dict[str, object]:
        """Return comparison, embedding shifts, and supported model predictions."""
        candidate_sequence = normalize_sequence(candidate_sequence)
        if wild_type_sequence is None:
            comparison: dict[str, object] = {
                "is_wildtype": None,
                "wt_len": None,
                "mut_len": len(candidate_sequence),
                "length_change": None,
                "change_type": "unknown_without_reference",
                "changes": None,
            }
            emb_l2_shift = None
            emb_cosine_distance = None
            embedding_status = "unavailable: no wild-type reference was provided"
            probability = None
            classification_status = (
                "unavailable: classification requires a wild-type reference"
            )
        else:
            wild_type_sequence = normalize_sequence(wild_type_sequence)
            comparison = compare_sequences(
                wild_type_sequence, candidate_sequence
            )
            if wild_type_sequence == candidate_sequence:
                emb_l2_shift = 0.0
                emb_cosine_distance = 0.0
            else:
                wild_type_embedding = self._sequence_embedding(wild_type_sequence)
                candidate_embedding = self._sequence_embedding(candidate_sequence)
                difference = candidate_embedding - wild_type_embedding
                emb_l2_shift = float(torch.linalg.vector_norm(difference).item())
                cosine_similarity = torch.nn.functional.cosine_similarity(
                    wild_type_embedding.unsqueeze(0),
                    candidate_embedding.unsqueeze(0),
                )
                emb_cosine_distance = float(
                    (1 - cosine_similarity).clamp(min=0, max=2).item()
                )
            embedding_status = "computed from full-sequence ESM-2 residue embeddings"

            change_type = comparison["change_type"]
            if change_type == "identical":
                probability = None
                classification_status = "not applicable: candidate is wild type"
            elif change_type == "substitution":
                probability = self._classify_single_substitution(
                    wild_type_sequence, candidate_sequence
                )
                classification_status = "predicted for a single substitution"
            else:
                probability = None
                classification_status = (
                    "unavailable: classification checkpoint was trained on "
                    "single substitutions only"
                )

        label = (
            int(probability >= self.classification_threshold)
            if probability is not None
            else None
        )
        return {
            **comparison,
            "embedding_status": embedding_status,
            "emb_l2_shift": emb_l2_shift,
            "emb_cosine_distance": emb_cosine_distance,
            "pred_reg": None,
            "pred_reg_status": (
                "unavailable: checkpoint has no regression head and the available "
                "clinical labels are binary"
            ),
            "pred_cls_prob": probability,
            "pred_cls_label": label,
            "pred_cls_threshold": self.classification_threshold,
            "pred_cls_status": classification_status,
            "conservation": None,
            "conservation_status": "unavailable: no sequence alignment was supplied",
        }

    def predict_candidates(
        self,
        wild_type_sequence: str,
        candidates: Sequence[tuple[str, str]],
    ) -> dict[str, object]:
        """Score and rank candidates by pathogenicity probability."""
        wild_type_sequence = normalize_sequence(wild_type_sequence)
        results: list[dict[str, object]] = []
        for candidate_id, sequence in candidates:
            result = self.predict_candidate(sequence, wild_type_sequence)
            result["candidate_id"] = candidate_id
            result["rank"] = None
            results.append(result)

        results.sort(
            key=lambda result: (
                float(result["pred_cls_prob"])
                if result["pred_cls_prob"] is not None
                else -1.0
            ),
            reverse=True,
        )
        rank = 0
        for result in results:
            if result["pred_cls_prob"] is not None:
                rank += 1
                result["rank"] = rank
        return {
            "ranking_metric": "pred_cls_prob descending (pathogenicity)",
            "candidates": results,
        }


def predict_pathogenicity(
    wild_type_fasta: str,
    mutation: str,
    checkpoint_path: str | Path,
    device: str = "cpu",
) -> float:
    """Backward-compatible pathogenicity prediction for a missense mutation."""
    wild_type_sequence = read_fasta_sequence(wild_type_fasta)
    candidate_sequence, _ = apply_mutation(wild_type_sequence, mutation)
    predictor = ProteinVariantPredictor(checkpoint_path, device=device)
    result = predictor.predict_candidate(candidate_sequence, wild_type_sequence)
    probability = result["pred_cls_prob"]
    if probability is None:
        raise RuntimeError("The checkpoint did not produce a classification score.")
    return float(probability)


def build_parser() -> argparse.ArgumentParser:
    """Build command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--candidate",
        help="Candidate raw sequence or single-record FASTA path/content.",
    )
    parser.add_argument(
        "--wild-type",
        help="Optional wild-type raw sequence or single-record FASTA path/content.",
    )
    parser.add_argument(
        "--candidates-fasta",
        help="Multi-record FASTA of candidate sequences for batch ranking.",
    )
    parser.add_argument(
        "--fasta",
        help="Legacy wild-type FASTA input; use with --mutation.",
    )
    parser.add_argument(
        "--mutation",
        help="Legacy missense mutation, e.g. A123V; use with --fasta.",
    )
    parser.add_argument(
        "--checkpoint",
        default="checkpoints/proteingym_mutation_predictor.pt",
    )
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    return parser


def main() -> None:
    """Run structured single-sequence or batch inference."""
    parser = build_parser()
    args = parser.parse_args()
    legacy_mode = args.fasta is not None or args.mutation is not None
    batch_mode = args.candidates_fasta is not None
    single_mode = args.candidate is not None
    if sum((legacy_mode, batch_mode, single_mode)) != 1:
        parser.error(
            "Provide either --candidate, --candidates-fasta, or the legacy "
            "combination --fasta and --mutation."
        )
    if legacy_mode and (args.fasta is None or args.mutation is None):
        parser.error("The legacy mode requires both --fasta and --mutation.")
    if batch_mode and args.wild_type is None:
        parser.error("--candidates-fasta requires --wild-type.")
    if legacy_mode and args.wild_type is not None:
        parser.error("Do not combine legacy --fasta with --wild-type.")

    predictor = ProteinVariantPredictor(
        args.checkpoint,
        device=args.device,
        classification_threshold=args.threshold,
    )
    if legacy_mode:
        wild_type_sequence = read_fasta_sequence(args.fasta)
        candidate_sequence, _ = apply_mutation(
            wild_type_sequence, args.mutation
        )
        output = predictor.predict_candidate(candidate_sequence, wild_type_sequence)
    elif batch_mode:
        wild_type_sequence = read_fasta_sequence(args.wild_type)
        output = predictor.predict_candidates(
            wild_type_sequence,
            read_fasta_records(args.candidates_fasta),
        )
    else:
        candidate_sequence = read_fasta_sequence(args.candidate)
        wild_type_sequence = (
            read_fasta_sequence(args.wild_type)
            if args.wild_type is not None
            else None
        )
        output = predictor.predict_candidate(
            candidate_sequence, wild_type_sequence
        )
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
