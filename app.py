"""Streamlit interface for structured protein-variant prediction."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st
import torch

from src.predict import ProteinVariantPredictor, read_fasta_records, read_fasta_sequence

st.set_page_config(page_title="Protein Variant Predictor", layout="wide")


@st.cache_resource
def load_predictor(checkpoint_path: str, device: str) -> ProteinVariantPredictor:
    """Load a predictor once per checkpoint and device."""
    return ProteinVariantPredictor(checkpoint_path, device=device)


def main() -> None:
    st.title("Protein Variant Predictor")
    st.caption(
        "Compare candidate protein sequences with a wild-type reference using "
        "ESM-2 embeddings and the saved pathogenicity classifier."
    )

    checkpoint_path = st.text_input(
        "Model checkpoint",
        value="checkpoints/proteingym_mutation_predictor.pt",
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    mode = st.radio("Input mode", ("Single candidate", "Batch FASTA"), horizontal=True)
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
    else:
        candidate_file = st.file_uploader(
            "Candidate sequences (multi-record FASTA)",
            type=("fa", "fasta", "faa", "txt"),
        )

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
                st.error("Enter a candidate amino-acid sequence.")
                return
            candidate_sequence = read_fasta_sequence(candidate_input)
            result = predictor.predict_candidate(
                candidate_sequence, wild_type_sequence
            )
            _display_single_result(result)
        else:
            if wild_type_sequence is None:
                st.error("Batch ranking requires a wild-type reference sequence.")
                return
            if candidate_file is None:
                st.error("Upload a multi-record FASTA with candidate sequences.")
                return
            candidates = read_fasta_records(
                candidate_file.getvalue().decode("utf-8")
            )
            result = predictor.predict_candidates(wild_type_sequence, candidates)
            _display_batch_result(result)
    except (ValueError, FileNotFoundError) as error:
        st.error(str(error))


def _display_single_result(result: dict[str, object]) -> None:
    st.subheader("Prediction")
    status = (
        "Wild type"
        if result["is_wildtype"] is True
        else str(result["change_type"]).replace("_", " ").title()
    )
    st.write(f"**Comparison:** {status}")

    first, second, third = st.columns(3)
    first.metric("ESM-2 L2 embedding shift", _format_metric(result["emb_l2_shift"]))
    second.metric(
        "ESM-2 cosine distance",
        _format_metric(result["emb_cosine_distance"]),
    )
    probability = result["pred_cls_prob"]
    third.metric(
        "Pathogenic probability",
        _format_metric(probability, percent=True),
    )
    if result["pred_cls_label"] is not None:
        st.write(
            f"**Predicted class:** {result['pred_cls_label']} "
            f"(threshold {result['pred_cls_threshold']:.2f})"
        )
    st.caption(str(result["pred_cls_status"]))

    if result["pred_reg"] is None:
        st.info(str(result["pred_reg_status"]))
    if result["conservation"] is None:
        st.caption(str(result["conservation_status"]))
    st.json(result)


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


def _format_metric(value: object, percent: bool = False) -> str:
    if value is None:
        return "Unavailable"
    numeric_value = float(value)
    return f"{numeric_value:.1%}" if percent else f"{numeric_value:.6f}"


if __name__ == "__main__":
    main()