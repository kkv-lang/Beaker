import unittest

import torch

from src.predict import ProteinVariantPredictor, compare_sequences


class FakePredictor(ProteinVariantPredictor):
    def __init__(self) -> None:
        self.classification_threshold = 0.5

    def _sequence_embedding(self, sequence: str) -> torch.Tensor:
        return torch.tensor(
            [float(len(sequence)), float(sum(ord(residue) for residue in sequence))]
        )

    def _classify_single_substitution(
        self,
        wild_type_sequence: str,
        candidate_sequence: str,
    ) -> float:
        return 0.9 if candidate_sequence[1] == "V" else 0.2


class CompareSequencesTests(unittest.TestCase):
    def test_identical_sequence_is_wild_type(self) -> None:
        result = compare_sequences("ACDE", "ACDE")
        self.assertTrue(result["is_wildtype"])
        self.assertEqual(result["change_type"], "identical")
        self.assertEqual(result["length_change"], 0)
        self.assertEqual(result["changes"], [])

    def test_substitution_is_reported_one_based(self) -> None:
        result = compare_sequences("ACDE", "AVDE")
        self.assertEqual(result["change_type"], "substitution")
        self.assertEqual(
            result["changes"],
            [
                {
                    "type": "substitution",
                    "position": 2,
                    "wild_type": "C",
                    "candidate": "V",
                }
            ],
        )

    def test_insertions_and_deletions_are_reported(self) -> None:
        insertion = compare_sequences("ACDE", "ACWDE")
        deletion = compare_sequences("ACWDE", "ACDE")
        self.assertEqual(insertion["change_type"], "insertion")
        self.assertEqual(insertion["length_change"], 1)
        self.assertEqual(insertion["changes"][0]["candidate"], "W")
        self.assertEqual(deletion["change_type"], "deletion")
        self.assertEqual(deletion["length_change"], -1)
        self.assertEqual(deletion["changes"][0]["wild_type"], "W")


class PredictionOutputTests(unittest.TestCase):
    def setUp(self) -> None:
        self.predictor = FakePredictor()

    def test_single_substitution_has_structured_scores(self) -> None:
        result = self.predictor.predict_candidate("AVDE", "ACDE")
        self.assertFalse(result["is_wildtype"])
        self.assertIsInstance(result["emb_l2_shift"], float)
        self.assertEqual(result["pred_cls_prob"], 0.9)
        self.assertEqual(result["pred_cls_label"], 1)
        self.assertIsNone(result["pred_reg"])

    def test_missing_reference_is_flagged_not_compared_to_itself(self) -> None:
        result = self.predictor.predict_candidate("AVDE")
        self.assertIsNone(result["is_wildtype"])
        self.assertIsNone(result["emb_l2_shift"])
        self.assertIsNone(result["emb_cosine_distance"])
        self.assertIsNone(result["pred_cls_prob"])
        self.assertIn("no wild-type reference", result["embedding_status"])

    def test_batch_candidates_are_ranked_by_classification_probability(self) -> None:
        result = self.predictor.predict_candidates(
            "ACDE",
            [("lower", "AWDE"), ("higher", "AVDE")],
        )
        candidates = result["candidates"]
        self.assertEqual(candidates[0]["candidate_id"], "higher")
        self.assertEqual(candidates[0]["rank"], 1)
        self.assertEqual(candidates[1]["candidate_id"], "lower")
        self.assertEqual(candidates[1]["rank"], 2)


if __name__ == "__main__":
    unittest.main()
