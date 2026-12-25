"""python -m unittest discover research/metrics"""
import unittest
from pathlib import Path

import build_catalog as b

SOURCES = [dict(id="x", name="X", kind="original", licence_or_terms="CC BY 4.0", credit_line="X")]
ROW = dict.fromkeys(b.COLS, "a") | {"family": "passing", "known_before_kickoff": "yes", "use_status": "used", "evidence_level": "guess",
                                    "test_priority": "low", "source_ids": "x"}


class Catalog(unittest.TestCase):
    def test_a_good_row_passes(self):
        self.assertEqual(b.problems([ROW], SOURCES), [])

    def test_faults_are_named(self):
        for change, words in (({"family": "kicking"}, "family"), ({"source_ids": "y"}, "unknown source"), ({"method": " "}, "no method"),
                              ({"evidence_level": "published study"}, "without a link")):
            self.assertIn(words, " ".join(b.problems([ROW | change], SOURCES)))
        self.assertIn("listed twice", b.problems([ROW, ROW], SOURCES)[0])
        self.assertIn("credit_line", b.problems([ROW], [SOURCES[0] | {"credit_line": ""}])[0])

    def test_the_saved_catalog_is_clean(self):
        here = Path(b.__file__).parent
        self.assertEqual(b.problems(b.load(here / "catalog.csv"), b.load(here / "sources.csv")), [])


if __name__ == "__main__":
    unittest.main()
