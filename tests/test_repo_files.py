"""Ticket ML-42 D3: coffeecv.repo_files.read_csv reads a field over the csv module's default limit. Plain unittest.

    python -m unittest tests.test_repo_files -v
"""
from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

from coffeecv.repo_files import read_csv


class ReadCsvTest(unittest.TestCase):
    def test_a_field_over_the_default_limit(self):
        """A painted label's strokes column reached 161,080 bytes in test2 (ML-42 D3), over the csv module's
        default field limit of 131,072; every label reader goes through read_csv."""
        strokes = "[" + ",".join(f"[{i},{i}]" for i in range(30_000)) + "]"
        self.assertGreater(len(strokes), 131_072)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "index.csv"
            with open(path, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=["id", "strokes"])
                w.writeheader()
                w.writerow({"id": "a", "strokes": strokes})
            self.assertEqual(read_csv(path), [{"id": "a", "strokes": strokes}])


if __name__ == "__main__":
    unittest.main()
