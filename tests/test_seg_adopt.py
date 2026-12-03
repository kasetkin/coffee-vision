"""coffeecv.seg_adopt: an owner-adopted segmenter candidate under its served name (ticket ML-40 D12, D15).

    python -m unittest tests.test_seg_adopt
"""
from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from coffeecv import seg_adopt


class TestAdopt(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.dir)
        self.weights = b"decoder bytes"
        (self.dir / "cand_s42.pt").write_bytes(self.weights)
        self.sha = hashlib.sha256(self.weights).hexdigest()
        self.card = {"name": "cand_s42", "seed": 42, "sha256": self.sha, "base_weights": "efficientvit_sam/x.pt",
                     "history": [{"epoch": 0}]}
        (self.dir / "cand_s42.json").write_text(json.dumps(self.card))

    def adopt(self):
        return seg_adopt.adopt(self.dir, "cand_s42", "v8", "ML-40 D15, 2026-12-03: the owner's words")

    def test_the_weights_are_the_candidates_byte_for_byte(self):
        self.adopt()
        self.assertEqual((self.dir / "v8.pt").read_bytes(), self.weights)

    def test_the_card_is_the_candidates_under_the_new_name_naming_the_candidate_and_the_decision(self):
        self.adopt()
        card = json.loads((self.dir / "v8.json").read_text())
        self.assertEqual(card["name"], "v8")
        self.assertEqual(card["adopted"], {"candidate": "cand_s42", "decision": "ML-40 D15, 2026-12-03: the owner's words"})
        self.assertEqual({k: v for k, v in card.items() if k not in ("name", "adopted")},
                         {k: v for k, v in self.card.items() if k != "name"})

    def test_a_candidate_whose_weights_are_not_its_cards_is_refused(self):
        (self.dir / "cand_s42.pt").write_bytes(b"other bytes")
        with self.assertRaisesRegex(ValueError, "sha256"):
            self.adopt()
        self.assertFalse((self.dir / "v8.pt").exists())


if __name__ == "__main__":
    unittest.main()
