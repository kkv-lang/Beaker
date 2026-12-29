"""Conservation summaries from user-supplied A3M or Stockholm alignments."""

from __future__ import annotations

from io import StringIO

from Bio import AlignIO, SeqIO

from src.data_loader import AMINO_ACIDS
from src.predict import normalize_sequence


def summarize_conservation(
    alignment_text: str,
    alignment_format: str,
    wild_type_sequence: str,
    changes: list[dict[str, object]],
) -> dict[str, object]:
    """Report WT and candidate residue frequencies at substituted sites."""
    wild_type_sequence = normalize_sequence(wild_type_sequence)
    rows = _read_alignment(alignment_text, alignment_format)
    if not rows:
        raise ValueError("The uploaded alignment contains no sequences.")
    row_lengths = {len(row) for row in rows}
    if len(row_lengths) != 1:
        raise ValueError("Alignment rows do not have a consistent aligned length.")

    reference_rows = [
        row for row in rows if row.replace("-", "") == wild_type_sequence
    ]
    if not reference_rows:
        raise ValueError(
            "No alignment row exactly matches the supplied wild-type sequence."
        )
    reference = reference_rows[0]

    substitutions: list[dict[str, object]] = []
    for change in changes:
        if change.get("type") != "substitution":
            continue
        position = int(change["position"])
        column = _alignment_column(reference, position)
        amino_acids = [
            row[column]
            for row in rows
            if row[column] in AMINO_ACIDS
        ]
        if not amino_acids:
            raise ValueError(
                f"Alignment column for wild-type position {position} has no residues."
            )
        wild_type_residue = str(change["wild_type"])
        candidate_residue = str(change["candidate"])
        substitutions.append(
            {
                "position": position,
                "wild_type": wild_type_residue,
                "candidate": candidate_residue,
                "wild_type_frequency": amino_acids.count(wild_type_residue)
                / len(amino_acids),
                "candidate_frequency": amino_acids.count(candidate_residue)
                / len(amino_acids),
                "gap_frequency": sum(row[column] == "-" for row in rows)
                / len(rows),
                "alignment_sequences": len(rows),
            }
        )

    return {
        "method": "residue frequencies in supplied alignment",
        "alignment_sequences": len(rows),
        "substitutions": substitutions,
    }


def _read_alignment(alignment_text: str, alignment_format: str) -> list[str]:
    normalized_format = alignment_format.lower().lstrip(".")
    if normalized_format == "a3m":
        records = list(SeqIO.parse(StringIO(alignment_text), "fasta"))
        rows = [
            "".join(
                residue.upper()
                for residue in str(record.seq)
                if not residue.islower() and residue != "."
            )
            for record in records
        ]
    elif normalized_format in {"sto", "stockholm"}:
        alignment = AlignIO.read(StringIO(alignment_text), "stockholm")
        rows = [str(record.seq).upper().replace(".", "-") for record in alignment]
    else:
        raise ValueError("Alignment format must be A3M or Stockholm.")
    return rows


def _alignment_column(reference: str, residue_position: int) -> int:
    if residue_position <= 0:
        raise ValueError("Mutation positions must be one-based positive integers.")
    sequence_position = 0
    for column, residue in enumerate(reference):
        if residue != "-":
            sequence_position += 1
        if sequence_position == residue_position and residue != "-":
            return column
    raise ValueError(
        f"Wild-type position {residue_position} is outside the aligned sequence."
    )
