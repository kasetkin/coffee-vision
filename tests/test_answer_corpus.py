"""The corpus of recorded answers (ticket OPS-33 D5, R2): what the deploy's checks and the timeline's schema make of
each case now is what they made of it when it was recorded. Plain unittest.

    python -m unittest tests.test_answer_corpus

tests/answer_corpus.py says what the corpus holds and how its output is recorded; a change that means to change an
output records it again (`python -m tests.answer_corpus --record`) and says so.
"""
from __future__ import annotations

import base64
import io
import unittest

from PIL import Image

from tests import answer_corpus


class TheCorpus(unittest.TestCase):
    def test_every_case_gives_its_recorded_output(self):
        self.assertEqual(answer_corpus.changed(answer_corpus.replay(), answer_corpus.recorded()), [])

    def test_every_preview_is_the_one_synthetic_jpeg(self):   # D5: no photo in it
        previews = set()
        for row in answer_corpus.read_jsonl(answer_corpus.ANSWERS):
            previews |= {line for line in row["answer"].splitlines() if '"jpeg": "' in line}
        pictures = set()
        for line in previews:
            data = base64.b64decode(line.split('"jpeg": "')[1].split('"')[0])
            try:
                im = Image.open(io.BytesIO(data))
            except OSError:
                continue   # a test's preview that is not a picture ("not an image")
            pictures.add((data, im.format, im.size))
        self.assertEqual(len(pictures), 1, "one picture only")
        self.assertEqual(pictures.pop()[1:], ("JPEG", (8, 6)))

    def test_the_corpus_is_large_enough_to_prove_something(self):   # the plan's P1: tests', eras', broken, random
        names = [row["name"] for row in answer_corpus.read_jsonl(answer_corpus.ANSWERS)]
        for prefix, fewest in (("test_front_queue", 10), ("test_front_check_service", 5), ("test_answer_check", 20),
                               ("hand_", 50), ("random_", 300)):
            with self.subTest(prefix=prefix):
                self.assertGreaterEqual(sum(n.startswith(prefix) for n in names), fewest)
        timelines = [row["name"] for row in answer_corpus.read_jsonl(answer_corpus.TIMELINES)]
        self.assertGreaterEqual(sum(n.startswith("test_timeline_schema") for n in timelines), 100)


if __name__ == "__main__":
    unittest.main()
