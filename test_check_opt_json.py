import csv
import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from check_opt_json import CheckSources


def pointing(name, ra, dec):
    return {"name": name, "ra": ra, "dec": dec, "tags": ["target"]}


class CheckSourcesTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.catalogue = Path(directory.name) / "catalogue.csv"

    def write_catalogue(self, rows):
        with self.catalogue.open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["Name", "RA", "DEC", "Notes"])
            writer.writerows(rows)

    def notes(self):
        with self.catalogue.open(newline="") as handle:
            return {row["Name"]: row["Notes"] for row in csv.DictReader(handle)}

    def check_sources(self, targets, **options):
        with redirect_stdout(io.StringIO()) as output:
            result = CheckSources(self.catalogue, {"current.json": targets}, **options)
        return result, output.getvalue()

    def test_rebuilds_generated_notes_and_keeps_valid_matches(self):
        self.write_catalogue([
            (
                "Cluster North", "01:00:00", "20:00:00",
                "Retain for follow-up  ; found in current.json; found in retired.JSON; "
                "found in planning notes",
            ),
            ("Confirmed | Field", "02:00:00", "20:00:00", "found in retired.json"),
            ("Nearby Field", "02:00:00", "20:00:32", "None"),
            ("Catalogue East", "03:00:00", "-20:00:00", "NA"),
        ])
        targets = [
            pointing("Cluster South", "01:01:00", "20:00:00"),
            pointing(" confirmed FIELD ", "02:00:00", "20:00:30"),
            pointing("East Pointing", "03:00:00", "-20:00:05"),
        ]
        result, report = self.check_sources(targets)

        self.assertEqual(result["unmatched_epoch_targets"], ["Cluster South"])
        self.assertIn("Cluster South", report)
        self.assertIn("no catalogue source within 30 arcsec", report)
        self.assertEqual(self.notes(), {
            "Cluster North": "Retain for follow-up  ; found in planning notes",
            "Confirmed | Field": "found in current.json",
            "Nearby Field": "None",
            "Catalogue East": "NA; found in current.json",
        })
        self.assertEqual(result["crossmatch_extremes"]["min"]["master_name"], "Catalogue East")
        self.assertEqual(result["crossmatch_extremes"]["max"]["master_name"], "Confirmed | Field")

        first_run = self.catalogue.read_bytes()
        self.check_sources(targets)
        self.assertEqual(self.catalogue.read_bytes(), first_run)

    def test_flags_exact_conflicts_and_ambiguous_matches(self):
        self.write_catalogue([
            ("Named Source", "01:00:00", "00:00:00", "found in older.json"),
            ("Neighbour A", "02:00:00", "00:00:00", ""),
            ("Neighbour B", "02:00:00", "00:00:15", ""),
            ("Duplicate", "03:00:00", "00:00:00", ""),
            ("Duplicate |", "03:00:00", "00:00:01", ""),
        ])
        result, report = self.check_sources([
            pointing("NamedSource", "02:00:00", "00:00:00"),
            pointing("New Neighbour", "02:00:00", "00:00:01"),
            pointing("Duplicate", "03:00:00", "00:00:00"),
            pointing("Named Source", "", ""),
        ])

        self.assertEqual(result["unmatched_epoch_targets"], [
            "NamedSource", "New Neighbour", "Duplicate", "Named Source",
        ])
        self.assertEqual(report.count("exact-name coordinate conflict"), 2)
        self.assertEqual(report.count("ambiguous match"), 2)
        self.assertIn("'Neighbour A' (1.000 arcsec), 'Neighbour B' (14.000 arcsec)", report)
        self.assertIn("'Named Source' (coordinates unavailable)", report)
        self.assertEqual(set(self.notes().values()), {""})

    def test_accepts_configured_tolerance_and_explicit_renamed_mapping(self):
        self.write_catalogue([
            ("Wider Match", "01:00:00", "00:00:00", ""),
            ("Group Reference", "02:00:00", "00:00:00", ""),
            ("Exact Conflict", "03:00:00", "00:00:00", ""),
        ])
        targets = [
            pointing("Wider Match", "01:00:00", "00:00:40"),
            pointing("Group Pointing", "02:10:00", "00:00:00"),
            pointing("Exact Conflict", "02:00:00", "00:00:00"),
            pointing("Unknown Mapping", "02:00:00", "00:00:00"),
        ]
        result, report = self.check_sources(
            targets,
            match_tolerance_arcsec=45,
            source_map={
                "group | pointing": "GroupReference",
                "Exact Conflict": "Group Reference",
                "Unknown Mapping": "Missing Source",
            },
        )

        self.assertEqual(result["unmatched_epoch_targets"], ["Exact Conflict", "Unknown Mapping"])
        self.assertIn("exact-name coordinate conflict", report)
        self.assertIn("mapped catalogue source 'Missing Source' is missing", report)
        self.assertIn("Source map matched 'Group Pointing'", report)
        self.assertAlmostEqual(result["crossmatch_extremes"]["min"]["sep_arcsec"], 40)
        self.assertGreater(result["crossmatch_extremes"]["max"]["sep_arcsec"], 45)
        self.assertEqual(self.notes(), {
            "Wider Match": "found in current.json",
            "Group Reference": "found in current.json",
            "Exact Conflict": "",
        })


if __name__ == "__main__":
    unittest.main()
