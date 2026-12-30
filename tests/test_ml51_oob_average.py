"""analysis/ml51/oob_average.py: the averaged head against its members on photos they did not train on (ML-51 D11)."""
import importlib.util
import sys
import unittest

import numpy as np

from coffeecv.config import REPO_ROOT

spec = importlib.util.spec_from_file_location("oob_average", REPO_ROOT / "analysis/ml51/oob_average.py")
oob = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = oob         # dataclasses looks its module up there
spec.loader.exec_module(oob)

CLASSES = ["Kenya", "Peru", "Nicaragua"]


def head(*bias) -> dict:
    """A head that answers by its bias alone, whatever the photo."""
    return {"weight": np.zeros((3, 2)), "bias": np.array(bias, float)}


class TestAnswer(unittest.TestCase):
    def test_probabilities_are_averaged_over_the_patches_as_serving_does(self):
        h = {"weight": np.array([[1.0, 0], [0, 1.0], [0, 0]]), "bias": np.zeros(3)}
        x = np.array([[9.0, 0], [0, 1.0], [0, 1.0]])                    # one sure Kenya patch, two unsure Peru ones
        p = np.exp(x @ h["weight"].T)
        np.testing.assert_allclose(oob.photo_probs(h, x), (p / p.sum(1, keepdims=True)).mean(0))

    def test_a_withheld_top_class_is_no_answer(self):
        self.assertEqual(oob.answer(head(0, 0, 5), np.zeros((2, 2)), CLASSES, {"Nicaragua"}), "")
        self.assertEqual(oob.answer(head(0, 1, 0), np.zeros((2, 2)), CLASSES, {"Nicaragua"}), "Peru")


class TestScore(unittest.TestCase):
    def rows(self, trained, heads, truth=None):
        photos = {"a": "Kenya", "b": "Kenya", "c": "Peru", "n": "Nicaragua"} if truth is None else truth
        return oob.compare(photos, {p: np.zeros((2, 2)) for p in photos}, heads, trained, CLASSES, {"Nicaragua"})

    def test_a_photo_is_scored_only_by_the_heads_that_did_not_train_on_it(self):
        heads = {1: head(3, 0, 0), 2: head(3, 0, 0), 3: head(0, 9, 0)}      # head 3 alone would turn every average
        rows = self.rows({1: set(), 2: set(), 3: {"a", "b"}}, heads)
        by = {r["photo"]: r for r in rows}
        self.assertEqual((by["a"]["members"], by["a"]["average"]), ({1: "Kenya", 2: "Kenya"}, "Kenya"))
        self.assertEqual((set(by["c"]["members"]), by["c"]["average"]), ({1, 2, 3}, "Peru"))

    def test_fewer_than_two_such_heads_or_a_withheld_country_is_left_out(self):
        heads = {1: head(3, 0, 0), 2: head(3, 0, 0)}
        rows = self.rows({1: {"a"}, 2: set()}, heads)
        self.assertEqual([r["photo"] for r in rows], ["b", "c"])

    def test_the_members_side_counts_each_photo_once(self):
        rows = [{"true": "Kenya", "average": "Kenya", "members": {1: "Kenya", 2: "Peru"}},
                {"true": "Peru", "average": "Peru", "members": {1: "Peru", 2: "Peru", 3: "Peru", 4: ""}}]
        self.assertEqual(oob.right(rows), (2.0, 1.25))
        f1_avg, f1_members = oob.macro_f1(rows)
        self.assertEqual(f1_avg, 1.0)
        # Kenya: tp .5, fp 0, fn .5; Peru: tp .75, fp .5, fn .25
        self.assertAlmostEqual(f1_members, (1 / 1.5 + 1.5 / 2.25) / 2)


class TestNeeded(unittest.TestCase):
    def test_two_heads_out_or_one_and_the_live_head(self):
        photos = {"a", "b", "c", "d"}
        trained = {1: {"b", "c", "d"}, 2: {"d"}, 3: {"b", "c", "d"}}
        self.assertEqual(oob.needed(photos, trained, live={"c"}), {"a", "b"})
        self.assertEqual(oob.needed(photos, trained, live=None), {"a"})


class TestSplit(unittest.TestCase):
    def test_a_recorded_runs_split_is_the_one_its_predictions_name(self):
        """exp302, the live head: rebuilt from dvc.lock at its commit, its held-out photos are its predictions' own."""
        run = oob.Run.read(302)
        try:
            split = run.split()
        except SystemExit as e:                                         # a checkout without the DVC cache
            self.skipTest(str(e))
        self.assertEqual(sum(map(len, split.values())), 1992)
        self.assertEqual(split["val"] | split["test"], run.predicted())


if __name__ == "__main__":
    unittest.main()
