import unittest

from models.conservation import summarize_conservation
from src.predict import compare_sequences


class ConservationTests(unittest.TestCase):
    def test_a3m_frequencies_are_reported_for_substitution(self) -> None:
        result = summarize_conservation(
            ">reference\nACDE\n>homolog1\nAVDE\n>homolog2\nACDE\n",
            "a3m",
            "ACDE",
            compare_sequences("ACDE", "AVDE")["changes"],
        )
        substitution = result["substitutions"][0]
        self.assertEqual(substitution["wild_type_frequency"], 2 / 3)
        self.assertEqual(substitution["candidate_frequency"], 1 / 3)


if __name__ == "__main__":
    unittest.main()
