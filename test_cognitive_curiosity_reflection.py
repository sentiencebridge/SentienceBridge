import unittest
from cognitive_curiosity_reflection import generate_questions, reflect

class CuriosityReflectionTests(unittest.TestCase):
    def test_questions_are_bounded_and_exclude_known_topics(self):
        result = generate_questions(["Consciousness and memory", "Memory shapes learning"], ["memory"], 2)
        self.assertLessEqual(len(result), 2)
        self.assertTrue(all(q["topic"] != "memory" for q in result))

    def test_empty_notes(self):
        self.assertEqual(generate_questions([]), [])

    def test_invalid_limit(self):
        with self.assertRaises(ValueError):
            generate_questions(["test"], limit=-1)

    def test_reflection_does_not_claim_truth(self):
        result = reflect(["Memory supports learning"], ["Learning depends on memory"])
        self.assertEqual(result["reviews"][0]["status"], "needs_evaluation")
        self.assertEqual(result["reviews"][0]["related_evidence_indices"], [0])

if __name__ == "__main__":
    unittest.main()
