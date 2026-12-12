"""coffeecv.class_list (ticket ML-3): one parser for classes.txt, in both formats. The D15 file gives one class
per country; an old "id;label" file -- the frozen list of every model fitted before ML-3 -- reads exactly as before. Plain
unittest, no data needed.

    python -m unittest discover -s tests -p 'test_class_list.py'
"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from coffeecv.class_list import ClassList, folder_classes, load_classes, read_coffees
from coffeecv.config import REPO_ROOT

# The D15 content, word for word from the ticket (docs/ml-0003_ticket_country_classes.html, D15).
D15 = """\
001;Ethiopia,Sidamo;
002;Kenya,Nyeri;AA
003;Colombia,Huila;PinkBourbon
004;CostaRica,Tarrazu;LaPastora
005;Guatemala,Acatenango;TataNahual
006;Brazil,Cerrado;
007;Brazil,Cerrado;MonteCristo
008;Ethiopia,Yirgacheffe,Kochere;
009;Vietnam,DakLak;Robusta
010;Indonesia,Java;
011;Peru,Junin,Satipo;Minca
012;Rwanda,Western,Rusizi;Gisuma
013;Brazil,SulDeMinas;
014;Colombia,Antioquia;Excelso
"""
# dataset/classes.txt today: D15 plus the coffees added since. 015 is the green Indonesia of 2026-10-21, a coffee
# other than 010's Java whose farm region is unknown (owner, 2026-10-21); 018 a Costa Rica (2026-11-11, ML-25).
# D15's 002 gained its washing station, Gatomboya, the same day (the owner). ML27_TXT is the file ML-27's model froze,
# when 018's region was unknown; 018 has since gained it: Las Lajas micromill's Finca La Mirella, Sabanilla de
# Alajuela in the Central Valley (the owner, 2026-11-13; the lot is the Mariana variety).
ML27_TXT = D15.replace("002;Kenya,Nyeri;AA\n", "002;Kenya,Nyeri,Gatomboya;AA\n") + """\
015;Indonesia;
016;Ethiopia,Guji,SukeQuto;Daannisa
017;Peru,Amazonas;Monteverde
018;CostaRica;
"""
CLASSES_TXT = ML27_TXT.replace("018;CostaRica;\n", "018;CostaRica,CentralValley,Sabanilla;LaMirella\n")
# 019, Nicaragua, a new country (the owner, 2026-12-07, ML-41): the eleventh class of the next classifier fitted.
# Kept out of CLASSES_TXT, which the ten-country tests read; ML-43's shipped model froze it (D13 withholds it).
LIVE_DATASET_CLASSES_TXT = CLASSES_TXT + "019;Nicaragua,NuevaSegovia,Dipilto;Macucane\n"
# An old-format frozen list, word for word: allrigs_cam_s123's (the same bytes as allrigs_dino3b16_s123's), from
# the 10-class models retired on 2026-10-06. Archived experiments' configs still name lists in this format.
OLD_FORMAT = """\
001;Ethiopia,Sidamo
002;Kenya,AA
003;Colombia,PinkBourbon
004;CostaRica,LaPastora
005;Guatemala,Tata
006;Brazil,Cerrado
007;Brazil,MonteCristo
008;Ethiopia,Kochere
009;Vietnam,Robusta
010;Indonesia,Java
"""
# The ten countries in the order of dataset_new_ignored/classes_short_map.txt, pinned here (Q5). The test checked
# them against that file until P10 deleted it with dataset_new_ignored/; this list is now the record.
COUNTRIES = ("Ethiopia", "Kenya", "Colombia", "CostaRica", "Guatemala", "Brazil", "Vietnam", "Indonesia",
             "Peru", "Rwanda")


def legacy_load_class_labels(path: Path) -> dict[str, str]:
    """dataset.load_class_labels as it was before ML-3, the reference for the old format."""
    labels = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or ";" not in line:
            continue
        cid, label = line.split(";", 1)
        labels[cid.strip()] = label.strip()
    return labels


class TestClassList(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def write(self, text: str) -> Path:
        path = self.tmp / "classes.txt"
        path.write_text(text)
        return path

    def test_d15_gives_one_class_per_country_in_first_appearance_order(self):
        classes = load_classes(self.write(D15))
        self.assertEqual(classes.keys, COUNTRIES)
        self.assertEqual(classes.labels, {k: k for k in COUNTRIES})      # D2: the key is shown as written
        self.assertEqual(classes.folders["Brazil"], ("006", "007", "013"))
        self.assertEqual(classes.folders["Ethiopia"], ("001", "008"))
        self.assertEqual(classes.folders["Colombia"], ("003", "014"))
        self.assertEqual(classes.folders["Peru"], ("011",))
        self.assertEqual(classes.key_of("013"), "Brazil")
        self.assertEqual(classes.index("CostaRica"), 3)
        with self.assertRaises(KeyError):
            classes.key_of("015")

    def test_order_follows_ids_not_line_order(self):
        lines = D15.splitlines()
        shuffled = "\n".join(lines[7:] + lines[:7]) + "\n"
        self.assertEqual(load_classes(self.write(shuffled)), load_classes(self.write(D15)))

    def test_dataset_classes_txt_is_d15_and_the_coffees_since(self):
        """Ticket ML-3 P4 wrote D15 to dataset/classes.txt, word for word (before it, the old ten-line list); a
        coffee joins with a line of its own after it."""
        self.assertEqual((REPO_ROOT / "dataset" / "classes.txt").read_text(), LIVE_DATASET_CLASSES_TXT)

    def test_a_coffee_of_unknown_region_joins_its_country(self):
        path = self.write(CLASSES_TXT)
        classes = load_classes(path)
        self.assertEqual(classes.keys, COUNTRIES)                       # no new country, so no new class
        self.assertEqual(classes.folders["Indonesia"], ("010", "015"))
        indonesia = {c.folder_id: c for c in read_coffees(path)}["015"]
        self.assertEqual((indonesia.country, indonesia.farm_region, indonesia.misc), ("Indonesia", None, None))

    def test_coffees_keep_farm_region_and_misc_apart(self):
        coffees = {c.folder_id: c for c in read_coffees(self.write(D15))}
        self.assertEqual(len(coffees), 14)
        kochere = coffees["008"]
        self.assertEqual((kochere.country, kochere.farm_region, kochere.misc),
                         ("Ethiopia", "Ethiopia,Yirgacheffe,Kochere", None))
        self.assertEqual((coffees["002"].farm_region, coffees["002"].misc), ("Kenya,Nyeri", "AA"))
        self.assertEqual(coffees["012"].label, "Rwanda,Western,Rusizi;Gisuma")

    def test_folder_classes_of_d15_are_sorted_folder_ids(self):
        classes = folder_classes(self.write(D15))
        self.assertEqual(classes.keys, tuple(f"{i:03d}" for i in range(1, 15)))
        self.assertEqual(classes.folders["013"], ("013",))

    def test_every_shipped_frozen_list_is_d15(self):
        frozen = sorted((REPO_ROOT / "models").glob("*.classes.txt"))
        self.assertTrue(frozen)
        # Shipped since ML-3: the D15 file, since ML-9 with class_015, since ML-27 ML-25's 016-018 and 002's washing
        # station; a model fitted since 018 gained its farm region freezes dataset/classes.txt as it was then; since
        # ML-43 (dino3b16_segxl0v8_s123) with 019, Nicaragua, as it is now.
        for path in frozen:
            with self.subTest(path=path.name):
                self.assertIn(path.read_text(),
                              (D15, D15 + "015;Indonesia;\n", ML27_TXT, CLASSES_TXT, LIVE_DATASET_CLASSES_TXT))

    def test_old_format_list_reads_as_before(self):
        path = self.write(OLD_FORMAT)
        before = legacy_load_class_labels(path)
        for classes in (load_classes(path), folder_classes(path)):
            self.assertEqual(list(classes.keys), sorted(before))
            self.assertEqual(classes.labels, before)
            self.assertEqual(classes.folders, {k: (k,) for k in before})
        self.assertTrue(all(c.country is None for c in read_coffees(path)))

    def test_bad_files_are_refused(self):
        bad = {
            "mixed": "001;Ethiopia,Sidamo;\n002;Kenya,AA\n",
            "non-ASCII": "001;Ethiopia,Sidamo;\n002;Colombia,Tarrazú;\n",
            "duplicate id": "001;Ethiopia,Sidamo;\n001;Kenya,Nyeri;AA\n",
            "duplicate id, old format": "001;Ethiopia,Sidamo\n001;Kenya,AA\n",
            "no country": "001;;\n",
            "three ;": "001;Kenya,Nyeri;AA;x\n",
            "four places": "001;A,B,C,D;\n",
            "no ;": "001 Ethiopia\n",
            "id not a number": "x01;Ethiopia,Sidamo;\n",
            "empty": "\n",
        }
        for name, text in bad.items():
            with self.subTest(name), self.assertRaises(ValueError):
                load_classes(self.write(text))

    def test_select_keeps_the_given_order(self):
        classes = folder_classes(self.write(D15)).select(["003", "001"])
        self.assertEqual(classes.keys, ("003", "001"))
        self.assertEqual(classes.labels["001"], "Ethiopia,Sidamo;")

    def test_a_folder_cannot_belong_to_two_classes(self):
        with self.assertRaises(ValueError):
            ClassList(("A", "B"), {"A": "A", "B": "B"}, {"A": ("001",), "B": ("001",)})


if __name__ == "__main__":
    unittest.main()
