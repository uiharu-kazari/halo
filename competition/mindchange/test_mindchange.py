"""Check reversible edits, split isolation, and the difference between state and format."""

import json
import unittest
from collections import Counter

from generate import DOMAINS, WORDING, rows
from report import paired
from scoring import score


class MindChangeTest(unittest.TestCase):
    def test_seed_pairing(self):
        wrong = [{"id": 0, "exact": False}]
        right = [{"id": 0, "exact": True}]
        comparison = paired([wrong, wrong], [right, wrong])
        self.assertEqual(comparison["n"], 1)
        self.assertEqual(comparison["change_ci95"], [0.5, 0.5])
        with self.assertRaises(ValueError):
            paired([wrong], [[{"id": 1, "exact": True}]])

    def test_replay(self):
        row = list(rows("dev", 6, 409))[-1]
        self.assertEqual(
            row["ops"], ["start", "shift", "set", "reset", "minus", "undo", "set", "minus", "set", "ignore"]
        )
        self.assertIn("8 visitors at 09:30 on Monday", row["messages"][1]["content"])
        self.assertEqual(row["answer"], {"day": "Wednesday", "time": "09:30", "visitors": 5, "route": "river"})

    def test_splits(self):
        prompts = set()
        for variants in WORDING.values():
            self.assertEqual(len(set(variants)), 4)
        for split, count, seed in (("train", 6144, 408), ("dev", 128, 409), ("test", 512, 410)):
            counts = Counter()
            for row in rows(split, count, seed):
                transcript = row["messages"][1]["content"]
                self.assertNotIn(transcript, prompts)
                prompts.add(transcript)
                turns = len(transcript.splitlines())
                if split == "train":
                    self.assertTrue(3 <= turns <= 8)
                    self.assertNotIn("conference room", transcript)
                    self.assertEqual(len(json.loads(row["messages"][-1]["content"])), 4)
                else:
                    counts[(row["domain"], turns)] += 1
                    self.assertEqual(len(row["ops"]), turns)
            if split != "train":
                self.assertEqual(counts, {(d, n): count // 16 for d in DOMAINS for n in (6, 10, 15, 20)})

    def test_grading(self):
        state = {"guests": 1, "day": "Friday"}
        result = score('```json\n{"day":"Friday","guests":1}\n```', state)
        self.assertTrue(result["exact"])
        self.assertFalse(result["strict"])
        self.assertTrue(score(json.dumps(state), state)["strict"])
        for bad in (
            "{}",
            "[]",
            '{"guests":true,"day":"Friday"}',
            '{"guests":1,"guests":1,"day":"Friday"}',
            '{"guests":1,"day":"Friday","extra":1}',
            json.dumps(state) * 2,
            "invalid",
        ):
            self.assertFalse(score(bad, state)["exact"])


if __name__ == "__main__":
    unittest.main()
