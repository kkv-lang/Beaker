"""Streamlit interface for structured protein-variant scoring."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st
import torch

from models.conservation import summarize_conservation
from src.predict import ProteinVariantPredictor, read_fasta_records, read_fasta_sequence

st.set_page_config(page_title="Protein Variant Predictor", layout="wide")


@st.cache_resource
def load_predictor(checkpoint_path: str, device: str) -> ProteinVariantPredictor:
    """Load a predictor once per checkpoint and device."""
    return ProteinVariantPredictor(checkpoint_path, device=device)


def main() -> None:
    st.title("Protein Variant Predictor")
    st.caption(
        "Compare protein sequences and score variants with the trained "
        "ESM-2 classifier."
    )
    input_column, result_column = st.columns([1, 1])
    with input_column:
        checkpoint_path = st.text_input(
            "Model checkpoint",
            value="checkpoints/proteingym_mutation_predictor.pt",
        )
        device = "cuda" if torch.cuda.is_available() else "cpu"
        mode = st.radio(
            "Input mode", ("Single candidate", "Batch FASTA"), horizontal=True
        )
        wild_type_input = st.text_area(
            "Wild-type reference sequence (optional for a single candidate)",
            height=140,
            help="Paste an amino-acid sequence or a single-record FASTA.",
        )
        candidate_input = ""
        candidate_file = None
        if mode == "Single candidate":
            candidate_input = st.text_area(
                "Candidate sequence",
                height=140,
                help="Paste an amino-acid sequence or a single-record FASTA.",
            )
            if _sequence_length_hint(candidate_input) in range(1, 50):
                st.caption(
                    "Short sequence: fragments lack full-protein folding context, "
                    "so this classifier's probability may be less reliable."
                )
            alignment_file = st.file_uploader(
                "Optional conservation alignment (.a3m or .sto)",
                type=("a3m", "sto"),
                key="scoring_alignment",
            )
        else:
            candidate_file = st.file_uploader(
                "Candidate sequences (multi-record FASTA)",
                type=("fa", "fasta", "faa", "txt"),
                key="batch_candidates",
            )
            alignment_file = None

        threshold = st.slider(
            "Pathogenic classification threshold",
            min_value=0.0,
            max_value=1.0,
            value=0.5,
            step=0.01,
        )
        submitted = st.button("Score candidate", type="primary")

    if not submitted:
        return
    if not Path(checkpoint_path).is_file():
        with result_column:
            st.error(f"Checkpoint does not exist: {checkpoint_path}")
        return

    try:
        predictor = load_predictor(checkpoint_path, device)
        predictor.classification_threshold = threshold
        wild_type_sequence = (
            read_fasta_sequence(wild_type_input)
            if wild_type_input.strip()
            else None
        )
        if mode == "Single candidate":
            if not candidate_input.strip():
                with result_column:
                    st.error("Enter a candidate amino-acid sequence.")
                return
            candidate_sequence = read_fasta_sequence(candidate_input)
            result = predictor.predict_candidate(
                candidate_sequence, wild_type_sequence
            )
            if alignment_file is not None and wild_type_sequence is not None:
                alignment_text = alignment_file.getvalue().decode("utf-8")
                result["conservation"] = summarize_conservation(
                    alignment_text,
                    Path(alignment_file.name).suffix,
                    wild_type_sequence,
                    result["changes"] or [],
                )
                result["conservation_status"] = (
                    "calculated from the user-supplied alignment"
                )
            with result_column:
                _display_single_result(
                    result, wild_type_sequence, candidate_sequence
                )
        else:
            if wild_type_sequence is None:
                with result_column:
                    st.error("Batch ranking requires a wild-type reference sequence.")
                return
            if candidate_file is None:
                with result_column:
                    st.error("Upload a multi-record FASTA with candidate sequences.")
                return
            candidates = read_fasta_records(
                candidate_file.getvalue().decode("utf-8")
            )
            result = predictor.predict_candidates(wild_type_sequence, candidates)
            with result_column:
                _display_batch_result(result)
    except (ValueError, FileNotFoundError) as error:
        with result_column:
            st.error(str(error))


def _display_single_result(
    result: dict[str, object],
    wild_type_sequence: str | None,
    candidate_sequence: str,
) -> None:
    st.subheader("Prediction")
    status = (
        "Wild type"
        if result["is_wildtype"] is True
        else str(result["change_type"]).replace("_", " ").title()
    )
    st.write(f"**Comparison:** {status}")
    if wild_type_sequence is not None:
        st.write(
            f"**Lengths:** wild type {result['wt_len']} aa; candidate "
            f"{result['mut_len']} aa; change {result['length_change']:+} aa"
        )
        _display_mutation_context(
            wild_type_sequence, candidate_sequence, result["changes"]
        )

    first, second, third = st.columns(3)
    first.metric("ESM-2 L2 embedding shift", _format_metric(result["emb_l2_shift"]))
    second.metric(
        "ESM-2 cosine distance",
        _format_metric(result["emb_cosine_distance"]),
    )
    third.metric(
        "Pathogenic probability",
        _format_metric(result["pred_cls_prob"], percent=True),
    )
    if result["pred_cls_label"] is not None:
        st.write(
            f"**Predicted class:** {result['pred_cls_label']} "
            f"(threshold {result['pred_cls_threshold']:.2f})"
        )
    st.caption(str(result["pred_cls_status"]))
    if result["pred_reg"] is None:
        st.info(str(result["pred_reg_status"]))

    conservation = result["conservation"]
    if conservation is None:
        st.caption(str(result["conservation_status"]))
    elif conservation["substitutions"]:
        st.write("**Sequence conservation**")
        st.dataframe(
            pd.DataFrame(conservation["substitutions"]),
            use_container_width=True,
            hide_index=True,
        )
    st.json(result)


def _display_mutation_context(
    wild_type_sequence: str,
    candidate_sequence: str,
    changes: object,
) -> None:
    if not isinstance(changes, list) or not changes:
        return
    if len(changes) == 1 and changes[0]["type"] == "substitution":
        change = changes[0]
        position = int(change["position"]) - 1
        start = max(0, position - 5)
        end = min(len(wild_type_sequence), position + 6)
        before = wild_type_sequence[start:position]
        after = candidate_sequence[position + 1 : end]
        mutation = f"[{change['wild_type']}→{change['candidate']}]"
        st.markdown(
            f"**Mutation context:** `...{before}` **`{mutation}`** "
            f"`{after}...`"
        )
        return
    st.write("**Changes:**")
    for change in changes:
        if change["type"] == "substitution":
            st.write(
                f"Position {change['position']}: "
                f"{change['wild_type']} → {change['candidate']}"
            )
        else:
            st.write(
                f"{str(change['type']).title()} after position "
                f"{change.get('after_position', change.get('position', '?'))}"
            )


def _display_batch_result(result: dict[str, object]) -> None:
    candidates = result["candidates"]
    rows = [
        {
            "rank": candidate["rank"],
            "candidate": candidate["candidate_id"],
            "change": candidate["change_type"],
            "pathogenic probability": candidate["pred_cls_prob"],
            "class": candidate["pred_cls_label"],
            "embedding L2 shift": candidate["emb_l2_shift"],
        }
        for candidate in candidates
    ]
    st.subheader("Candidate ranking")
    st.caption(str(result["ranking_metric"]))
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    st.info(
        "Continuous assay fitness is unavailable because this checkpoint was "
        "trained only on binary clinical labels."
    )
    st.json(result)


def _sequence_length_hint(sequence_text: str) -> int:
    return sum(
        len(line.strip())
        for line in sequence_text.splitlines()
        if line.strip() and not line.lstrip().startswith(">")
    )


def _format_metric(value: object, percent: bool = False) -> str:
    if value is None:
        return "Unavailable"
    numeric_value = float(value)
    return f"{numeric_value:.1%}" if percent else f"{numeric_value:.6f}"


if __name__ == "__main__":
    main()
