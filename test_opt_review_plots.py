import csv
import json
import re
import subprocess
import sys
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import numpy as np
from astropy import units as u
from astropy.coordinates import AltAz, HADec, SkyCoord
from astropy.time import Time
from astropy.utils import iers

from check_opt_json import _canonical_name, _load_epoch_json, _skycoord
from opt_review_plots import (
    MEERKAT, SIDEREAL_RATE, _brackets, _scan_records, elevation_review, offline_ephemeris, write_report,
)
from opt_solar_review import _saved_scans, _scan_minima, _utc_intervals


def target(name, dec, tags, **extra):
    return {"name": name, "ra": "04:00:00", "dec": dec, "tags": tags, **extra}


def simulation(date="2024-03-20"):
    """Two science tracks with a slew between them and a shared gain bracket."""
    entries = [
        ("10:30:00", "Observation start up"),
        ("10:30:16", "Tracked OuterGain for 10 seconds"),
        ("10:32:30", "Tracked Field Group for 120 seconds"),
        ("10:33:15", "Tracked Single for 40 seconds"),
        ("10:33:35", "Tracked OuterGain for 10 seconds"),
        ("10:33:35", "Total observation time 215.00 sec (3.58 min)"),
    ]
    return "\n".join(f"{date} {time}Z - {message}" for time, message in entries)


class ReportTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.catalogue = self.folder / "catalogue.csv"
        with self.catalogue.open("w", newline="") as handle:
            csv.writer(handle).writerows([
                ["Name", "RA", "DEC", "Source ID"],
                ["Galaxy A", "04:00:00", "-30:20:00", "A"],
                ["Galaxy B", "04:00:00", "-29:40:00", "B"],
                ["Single", "04:00:00", "-35:00:00", "C"],
            ])

    def epoch(self, filename, band, *, simulation_date="2024-03-20", horizon=15, **group_fields):
        path = self.folder / filename
        path.write_text(json.dumps({
            "proposal_id": "Test proposal",
            "lst_start": "23:30",
            "lst_start_end": "01:30",
            "horizon": horizon,
            "obs_setup": {"mandatory_night_obs": True},
            "instrument": {"band": band},
            "blocks": [{"targets": [
                target("OuterGain | Alias", "-24:00:00", ["gaincal"]),
                target("NearGain", "-30:01:00", ["gaincal"]),
                target("Field Group", "-30:00:00", ["target"], **group_fields),
                target("Single", "-35:00:00", ["target"]),
            ]}],
            "last_simulation": simulation(simulation_date),
        }), encoding="utf-8")
        return path

    def run_audit(self, *options):
        script = Path(__file__).with_name("check_opt_json.py")
        subprocess.run([sys.executable, str(script), "--master-csv", str(self.catalogue), *map(str, options)],
                       capture_output=True, text=True, check=True)

    def report_data(self, path):
        html = path.read_text(encoding="utf-8")
        return json.loads(re.search(r'<script id="report-data" type="application/json">(.*?)</script>', html, re.S)[1])

    def test_opt_in_and_band_specific_membership(self):
        l_band = self.epoch("l.json", "l", member_source_ids=["A", "B"])
        repeated_l_band = self.epoch("l-second.json", "l", horizon=12)
        uhf = self.epoch("uhf.json", "u", simulation_date="2024-03-27", horizon=20)
        common = ["--epoch-json", l_band, repeated_l_band, uhf]
        date_range = ("--solar-date-range", "2025-02-01", "2025-02-08")
        report = self.folder / "OPT_SBsummary.html"
        markdown = self.folder / "OPT_SBsummary.md"
        self.run_audit(*common, *date_range)
        self.assertFalse(report.exists())
        summary = markdown.read_text()
        self.assertNotIn("OPT_SBsummary.html", summary)
        self.assertIn("## Elevation limit", summary)
        self.assertIn("| l-second.json | 12.0° **Flagged (expected 15°)** | 4 of 4 |", summary)
        self.assertIn("| uhf.json | 20.0° **Flagged (expected 15°)** | 4 of 4 |", summary)

        config = self.folder / "config.json"
        config.write_text(json.dumps({"allocation_hours": {"blocks": {"uhf.json": 0.25}}}))
        self.run_audit(*common, "--plots", "--plot-config", config, *date_range)
        self.assertIn("(OPT_SBsummary.html)", markdown.read_text())
        data = self.report_data(report)

        elevation = {entry["file"]: entry for entry in data["elevation"]["epochs"]}
        self.assertEqual(data["elevation"]["limit_deg"], 15)
        self.assertTrue(elevation["l-second.json"]["horizon_differs"])
        self.assertTrue(elevation["uhf.json"]["horizon_differs"])
        self.assertFalse(elevation["l.json"]["horizon_differs"])
        self.assertEqual(elevation["l-second.json"]["violations"], elevation["l.json"]["violations"])
        self.assertEqual(data["science_seconds"], 480)
        self.assertEqual(data["elapsed_seconds"], 645)
        solar = data["solar"]["epochs"]
        self.assertEqual(len(solar), 3)
        self.assertTrue(all(row["forecast_dates"] == ["2025-02-01", "2025-02-08"] for row in solar))
        self.assertEqual({row["role"] for row in solar[0]["scans"]}, {"Science", "Gain"})
        self.assertEqual(len(solar[0]["forecast"]["days"]), 8)
        self.assertEqual(len(solar[0]["forecast"]["windows"]), 2)
        self.assertTrue(all(row["closest_utc"] for row in solar[0]["scans"]))
        self.assertIn("## Solar avoidance", markdown.read_text())
        by_band = {b["band"]: b for b in data["blocks"]}
        self.assertEqual(by_band["UHF"]["budget"]["allocation"], 0.25)
        self.assertTrue(by_band["L"]["window"]["wrap"])
        self.assertIsNotNone(by_band["L"]["window"]["simulated"])
        self.assertTrue(by_band["L"]["window"]["solar"])
        self.assertEqual(by_band["UHF"]["frequencies"], [544, 816, 1088])
        groups = [pointing for pointing in data["pointings"] if pointing["name"] == "Field Group"]
        self.assertEqual([p["status"] for p in groups], ["Confirmed members", "Confirmed members", "Unresolved"])
        self.assertEqual({link["kind"] for link in groups[-1]["links"]}, {"candidate"})
        for source in data["catalogue"][:2]:
            self.assertEqual(source["coverage"]["L"]["seconds"], 240)
            self.assertEqual(source["coverage"]["UHF"]["seconds"], 0)
            self.assertEqual(source["coverage"]["UHF"]["unresolved"], ["Field Group"])

        l_block = by_band["L"]
        self.assertEqual(l_block["brackets"][0]["gain"], "OuterGain")
        self.assertEqual(l_block["brackets"][0]["scans"], [1, 2])
        self.assertEqual(l_block["brackets"][0]["cadence"], 199)
        self.assertEqual(l_block["scans"][1]["start"] - l_block["scans"][0]["end"], 14)
        self.assertAlmostEqual(l_block["scans"][1]["separation"], 6.0)

        config.write_text(json.dumps({"group_membership": {"UHF": {"Field Group": ["A", "B"]}}}))
        self.run_audit(*common, "--plots", "--plot-config", config, *date_range)
        approved = self.report_data(report)
        self.assertEqual(approved["science_seconds"], data["science_seconds"])
        self.assertEqual(approved["elapsed_seconds"], data["elapsed_seconds"])
        for source in approved["catalogue"][:2]:
            self.assertEqual(source["coverage"]["UHF"], {"seconds": 120, "unresolved": []})

    def test_default_solar_dates_use_a_calendar_year_per_epoch(self):
        leap = self.epoch("leap.json", "l", simulation_date="2024-03-01")
        data = json.loads(leap.read_text())
        data["last_simulation"] = data["last_simulation"].replace(" 10:", " 00:").replace("Z -", "+02:00 -")
        leap.write_text(json.dumps(data), encoding="utf-8")

        other = self.epoch("other.json", "u", simulation_date="2024-03-02")
        self.run_audit("--epoch-json", leap, other, "--plots")

        solar = self.report_data(self.folder / "OPT_SBsummary.html")["solar"]
        epochs = {epoch["file"]: epoch for epoch in solar["epochs"]}
        self.assertEqual(epochs["leap.json"]["forecast_dates"], ["2024-02-29", "2025-02-28"])
        self.assertEqual(epochs["other.json"]["forecast_dates"], ["2024-03-02", "2025-03-02"])
        for epoch in epochs.values():
            days = epoch["forecast"]["days"]
            self.assertEqual([days[0]["date"], days[-1]["date"]], epoch["forecast_dates"])
            self.assertEqual(len(days), 366)
        self.assertIn("Date search: 2024-02-29 through 2025-02-28 UTC, inclusive.",
                      (self.folder / "OPT_SBsummary.md").read_text())

    def test_solar_scheduling_dates_exclude_avoid_dates_without_rescoring(self):
        path = self.epoch("scheduling.json", "l")
        options = ("--plots", "--solar-date-range", "2025-02-01", "2025-02-15")
        report = self.folder / "OPT_SBsummary.html"
        self.run_audit("--epoch-json", path, *options)
        baseline = self.report_data(report)["solar"]["epochs"][0]["forecast"]["days"]
        avoided = max(baseline, key=lambda day: day["separation_deg"])["date"]
        eligible = [day for day in baseline if day["date"] != avoided]
        preferred = min(eligible, key=lambda day: day["separation_deg"])["date"]

        data = json.loads(path.read_text())
        data["obs_setup"]["avoid_dates"] = [f"{avoided}T02:00:00+02:00", "2025-01-31", avoided]
        data["obs_setup"]["preferred_dates"] = [preferred, avoided, "invalid"]
        path.write_text(json.dumps(data), encoding="utf-8")

        blocked = self.epoch("blocked.json", "l")
        blocked_data = json.loads(blocked.read_text())
        blocked_data["obs_setup"]["avoid_dates"] = [day["date"] for day in baseline]
        blocked.write_text(json.dumps(blocked_data), encoding="utf-8")
        self.run_audit("--epoch-json", path, blocked, *options)

        solar = self.report_data(report)["solar"]
        epochs = {epoch["file"]: epoch for epoch in solar["epochs"]}
        epoch = epochs["scheduling.json"]
        self.assertEqual(epoch["avoid_dates"], ["2025-01-31", avoided])
        self.assertEqual(epoch["preferred_dates"], sorted([preferred, avoided]))
        self.assertTrue(epoch["schedule_date_notes"])
        forecast = epoch["forecast"]
        self.assertEqual([day["separation_deg"] for day in forecast["days"]],
                         [day["separation_deg"] for day in baseline])
        avoided_day = next(day for day in forecast["days"] if day["date"] == avoided)
        self.assertTrue(avoided_day["avoided"])
        self.assertIsNone(avoided_day["start_utc"])
        self.assertEqual(forecast["best"]["date"], max(eligible, key=lambda day: day["separation_deg"])["date"])
        self.assertTrue(forecast["windows"])
        self.assertTrue(all(not (window["from"] <= avoided <= window["to"]) for window in forecast["windows"]))
        self.assertIsNone(epochs["blocked.json"]["forecast"]["best"])
        self.assertEqual(epochs["blocked.json"]["forecast"]["windows"], [])

        markdown = (self.folder / "OPT_SBsummary.md").read_text().split("### scheduling.json", 1)[1]
        self.assertIn(f"| {avoided} | Avoid and preferred (excluded) |", markdown)
        self.assertIn(f"| {preferred} | Preferred |", markdown)
        self.assertIn("| 2025-01-31 | Avoid |", markdown)
        self.assertLess(markdown.index("| Source | Role |"), markdown.index(f"| {avoided} |"))

    def test_default_solar_dates_require_a_saved_start(self):
        path = self.epoch("missing-start.json", "l")
        data = json.loads(path.read_text())
        data["desired_start_time"] = "2024-03-20T10:30:00Z"
        data["last_simulation"] = "\n".join(simulation().splitlines()[1:])
        path.write_text(json.dumps(data), encoding="utf-8")
        self.run_audit("--epoch-json", path, "--plots")

        epoch = self.report_data(self.folder / "OPT_SBsummary.html")["solar"]["epochs"][0]
        self.assertIsNone(epoch["forecast_dates"])
        self.assertIsNone(epoch["forecast"])
        self.assertIn("Saved simulation start unavailable", epoch["forecast_issue"])

    def test_report_uses_stale_bundled_iers_predictions_offline(self):
        table = iers.IERS_Auto.read(iers.IERS_A_FILE)
        prediction_start = table.meta["predictive_mjd"]
        observation = Time(prediction_start + 1, format="mjd")
        stale_clock = Time(prediction_start + 90, format="mjd")
        path = self.epoch("prediction.json", "l")
        epoch = _load_epoch_json(str(path))
        epoch["simulation_lines"] = simulation(observation.to_datetime().date().isoformat()).splitlines()
        report = self.folder / "OPT_SBsummary.html"

        with patch.object(Time, "now", return_value=stale_clock), iers.earth_orientation_table.set(table):
            with iers.conf.set_temp("auto_max_age", 30):
                write_report(report, "Test proposal", [epoch], {}, None, {}, _skycoord, _canonical_name)
                self.assertEqual(iers.conf.auto_max_age, 30)

        window = self.report_data(report)["blocks"][0]["window"]
        self.assertGreaterEqual(window["simulated"], 0)
        self.assertLess(window["simulated"], 24)
        self.assertIn("lowest_elevation", window)
        self.assertEqual(window["notes"].count("Earth orientation uses bundled IERS predictions."), 1)

    def test_different_gain_names_do_not_form_a_bracket(self):
        records = [
            {"name": "A", "position": [1, -20], "roles": ["gaincal"]},
            {"name": "B", "position": [1, -30], "roles": ["gaincal"]},
            {"name": "Target", "position": [1, -35], "roles": ["target"]},
        ]
        epoch = {"simulation_lines": [
            "Tracked A for 60 seconds", "Tracked Target for 120 seconds", "Tracked B for 60 seconds",
        ]}
        scans, start, origin, elapsed = _scan_records(epoch, records, str.lower)
        self.assertEqual([start, origin, elapsed], [None, None, None])
        self.assertEqual(_brackets(scans, records, str.lower), [])
        self.assertEqual(scans[1]["bracket_status"], "Different gain calibrators: A / B")

    def test_solar_refines_between_endpoints_near_the_limit(self):
        origin = datetime(2025, 2, 1, tzinfo=timezone.utc)
        scan = {"start": 0, "end": 60, "position": [20, -35]}

        def separations(times, positions, site):
            offsets = (times - Time(origin)).sec
            return 14.9995 + .00001 * (offsets - 15) ** 2

        with patch("opt_solar_review._topocentric_separations", side_effect=separations) as measured:
            [(closest, separation)] = _scan_minima(origin, [scan], limit=15, site=MEERKAT)
        np.testing.assert_allclose((measured.call_args_list[0].args[0] - Time(origin)).sec, [0, 60], atol=1e-8)
        self.assertEqual(closest, 15)
        self.assertLess(separation, 15)

    def test_missing_track_timestamp_remains_unverified(self):
        targets = [{"name": "Source", "position": [20, -35], "roles": ["target"]}]
        lines = [
            "2025-02-01 01:00:00Z - Observation start up",
            "2025-02-01 01:02:00 - Tracked Source for 120 seconds",
            "2025-02-01 01:02:00Z - Total observation time 120 sec",
        ]
        scans = _scan_records({"simulation_lines": lines}, targets, str.lower)
        rows, _, forecast, limit = _saved_scans((targets, *scans), "S2", MEERKAT, lines)
        self.assertEqual(limit, 10)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["status"], "Unverified")
        self.assertIn("UTC track timestamp", rows[0]["issue"])
        self.assertEqual(forecast, [])

    def test_wrapped_lst_window_includes_both_sides_of_utc_midnight(self):
        intervals = list(_utc_intervals(0, 23, 1, SIDEREAL_RATE))
        self.assertEqual(len(intervals), 2)
        self.assertEqual(intervals[0][0], 0)
        self.assertAlmostEqual(intervals[0][1], 3600 / SIDEREAL_RATE)
        self.assertAlmostEqual(intervals[1][0], 23 * 3600 / SIDEREAL_RATE)
        self.assertLess(intervals[1][1], 86400)


class ElevationTests(unittest.TestCase):
    def test_saved_scan_dips_below_limit_between_coarse_samples(self):
        start = Time(datetime(2025, 2, 1, tzinfo=timezone.utc))
        epoch = {"file": "low.json", "horizon": 10, "simulation_lines": [
            "2025-02-01 02:20:00+02:00 - Tracked Source for 1200 seconds",
            "2025-02-01 02:22:00 - Tracked Source for 120 seconds",
        ]}
        with offline_ephemeris():
            transit = HADec(obstime=start + 300 * u.s, location=MEERKAT)
            declination = -90 - 15 - MEERKAT.lat.deg + 0.001
            coord = SkyCoord(180 * u.deg, declination * u.deg, frame=transit).icrs
            coarse = AltAz(obstime=start + [0, 600, 1200] * u.s, location=MEERKAT)
            self.assertTrue(np.all(coord.transform_to(coarse).alt.deg > 15))

            targets = [{"name": "Source", "position": [coord.ra.deg, coord.dec.deg], "roles": ["target"]}]
            prepared = {epoch["file"]: (targets, *_scan_records(epoch, targets, str.lower))}
            result = elevation_review([epoch], prepared)[epoch["file"]]

        self.assertTrue(result["horizon_differs"])
        self.assertEqual(result["scan_count"], 2)
        self.assertEqual(result["checked_scan_count"], 1)
        [violation] = result["violations"]
        self.assertEqual(violation["name"], "Source")
        self.assertEqual(violation["start"], "2025-02-01T00:00:00Z")
        self.assertEqual(violation["end"], "2025-02-01T00:20:00Z")
        self.assertAlmostEqual((Time(violation["minimum_utc"]) - start).sec, 300, delta=0.01)
        self.assertAlmostEqual(violation["minimum_elevation"], 14.999, places=3)

    def test_horizon_settings_are_audited_without_a_simulation(self):
        for settings, expected, differs, issue in [
            ({"horizon": 15}, 15, False, None),
            ({"horizon": "15.0"}, 15, False, None),
            ({"horizon": 20}, 20, True, None),
            ({"horizon": 12}, 12, True, None),
            ({}, None, False, "Missing JSON horizon"),
            ({"horizon": None}, None, True, "Invalid JSON horizon"),
            ({"horizon": float("nan")}, None, True, "Invalid JSON horizon"),
            ({"horizon": "invalid"}, None, True, "Invalid JSON horizon"),
        ]:
            with self.subTest(settings=settings):
                epoch = {"file": "empty.json", **settings}
                result = elevation_review([epoch], {"empty.json": ([], [], None, None, None)})["empty.json"]
                self.assertEqual(result["horizon"], expected)
                self.assertEqual(result["horizon_differs"], differs)
                self.assertEqual(result["checked_scan_count"], 0)
                self.assertEqual(result["violations"], [])
                self.assertEqual(result["horizon_issue"], issue)


if __name__ == "__main__":
    unittest.main()
