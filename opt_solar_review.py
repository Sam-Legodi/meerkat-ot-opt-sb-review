"""Solar avoidance for saved OPT scans and date searches using their offsets."""

from __future__ import annotations

import re
from collections import defaultdict
from datetime import datetime, time, timedelta, timezone
from math import ceil
from pathlib import Path

import numpy as np
from astropy import units as u
from astropy.coordinates import AltAz, SkyCoord, UnitSphericalRepresentation, get_body
from astropy.time import Time


SECONDS_PER_DAY = 86400
SAVED_STEP_S = 60
NEAR_LIMIT_DEG = 0.25
FINE_STEP_S = 5
FORECAST_EPHEMERIS_STEP_S = 600
FORECAST_START_STEP_S = 300
FORECAST_REFINE_STEP_S = 30
WINDOW_DAYS = 7
DEFAULT_DATE_SPAN_DAYS = 7
REPORT_WINDOWS = 3

ROLE_LABELS = {
    "target": "Science", "gaincal": "Gain", "bpcal": "Bandpass",
    "polcal": "Polarisation", "delaycal": "Delay", "pointingcal": "Pointing",
    "other": "Unknown",
}
OBSERVED = re.compile(r"^(?:(?:\d{4}-\d{2}-\d{2})[^\n]+?\s+-\s+)?(.+?) observed for (\d+(?:\.\d+)?) sec", re.I)


def _limit(band):
    if band == "UHF":
        return 15.0
    if band == "L" or re.fullmatch(r"S[0-4]?(?: BAND)?", band):
        return 10.0
    return None


def _samples(first, last, step):
    return np.linspace(first, last, max(1, ceil((last - first) / step)) + 1)


def _utc_text(value):
    return value.astimezone(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _topocentric_separations(times, positions, site):
    frame = AltAz(obstime=times, location=site)
    targets = SkyCoord(positions[:, 0], positions[:, 1], unit="deg").transform_to(frame)
    sun = get_body("sun", times, site, ephemeris="builtin").transform_to(frame)
    return targets.separation(sun).deg


def _scan_minima(origin, scans, limit, site):
    """Return the closest sampled offset and angle for each timed scan."""
    offsets = [_samples(s["start"], s["end"], SAVED_STEP_S) for s in scans]
    sizes = [len(values) for values in offsets]
    positions = np.array([s["position"] for s in scans])
    distances = _topocentric_separations(
        Time(origin) + np.concatenate(offsets) * u.s, np.repeat(positions, sizes, axis=0), site,
    )
    minima = []
    for i, (values, angles) in enumerate(zip(offsets, np.split(distances, np.cumsum(sizes)[:-1]))):
        best = int(np.argmin(angles))
        minimum = float(angles[best])
        offset = float(values[best])
        # A near-limit scan merits a finer grid across its entire duration.
        if limit is not None and abs(minimum - limit) <= NEAR_LIMIT_DEG:
            fine = _samples(values[0], values[-1], FINE_STEP_S)
        elif 0 < best < len(values) - 1:
            fine = _samples(values[best - 1], values[best + 1], FINE_STEP_S)
        else:
            fine = None
        if fine is not None:
            refined = _topocentric_separations(
                Time(origin) + fine * u.s, np.broadcast_to(positions[i], (len(fine), 2)), site,
            )
            j = int(np.argmin(refined))
            if refined[j] < minimum:
                offset, minimum = float(fine[j]), float(refined[j])
        minima.append((offset, minimum))
    return minima


def _log_matches_totals(lines, scans):
    reported = defaultdict(float)
    for line in lines:
        if match := OBSERVED.match(line.strip()):
            reported[match[1].strip().casefold()] += float(match[2])
    if not reported:
        return True
    tracked = defaultdict(float)
    for scan in scans:
        tracked[scan["name"].casefold()] += scan["duration"]
    return all(abs(reported[name] - tracked[name]) < 0.5 for name in list(reported))


def _saved_scans(prepared, band, site, simulation_lines):
    targets, scans, start, origin, elapsed = prepared
    limit = _limit(band)
    notes = []
    if not scans:
        notes.append("Positive-duration scan records unavailable.")
    if elapsed is None:
        notes.append("OPT completion summary unavailable. Scan coverage is unverified.")
    if limit is None:
        notes.append("Solar avoidance limit unavailable for this receiver band.")
    if not start:
        notes.append("Simulated UTC start unavailable. Saved scan offsets cannot be shifted to new dates.")
    log_complete = _log_matches_totals(simulation_lines, scans)
    if not log_complete:
        notes.append("Completed tracks disagree with OPT's per-source totals. Scan coverage is unverified.")

    usable = []
    rows = []
    previous_end = None
    for scan in scans:
        position = targets[scan["target"]]["position"] if scan["target"] is not None else None
        reasons = []
        starts = scan["start"]
        if starts is None:
            reasons.append("UTC track timestamp unavailable")
        elif start and starts < -1:
            reasons.append("Track starts before the recorded observation start")
        elif elapsed is not None and scan["end"] > elapsed + 1:
            reasons.append("Track ends after the reported observation duration")
        elif previous_end is not None and starts < previous_end - 1:
            reasons.append("Track overlaps a preceding logged scan")
        if scan["end"] is not None:
            previous_end = scan["end"] if previous_end is None else max(previous_end, scan["end"])
        if position is None:
            reasons.append("JSON coordinates missing or ambiguous")
        role = scan["role"]
        if role == "other":
            extra = set(targets[scan["target"]].get("tags", [])) if scan["target"] is not None else set()
            role = next((r for r in ("delaycal", "pointingcal") if r in extra), role)
            if role == "other":
                reasons.append("Science or calibrator role unverified")
        row = {"source": scan["name"], "role": ROLE_LABELS[role], "limit_deg": limit,
               "start_seconds": starts, "end_seconds": scan["end"],
               "closest_utc": None, "closest_seconds": None, "separation_deg": None,
               "issue": "; ".join(reasons), "status": "Unverified"}
        if starts is not None and position is not None:
            usable.append((row, {**scan, "position": position, "role": role}))
        rows.append(row)

    if usable:
        for (row, _), (offset, minimum) in zip(usable, _scan_minima(origin, [scan for _, scan in usable], limit, site)):
            row.update(closest_utc=_utc_text(origin + timedelta(seconds=offset)),
                       closest_seconds=offset, separation_deg=minimum)
            if limit is not None and minimum < limit:
                row["status"] = "Violation"
            elif limit is not None and not row["issue"]:
                row["status"] = "Clear"
    can_predict = bool(log_complete and scans and start and elapsed is not None and limit is not None
                       and len(usable) == len(scans) and not any(row["issue"] for row in rows))
    return rows, notes, [scan for _, scan in usable] if can_predict else [], limit


class _SolarGrid:
    """One topocentric solar ephemeris shared by all date searches."""

    def __init__(self, dates, max_offset, site):
        first, last = dates
        ndays = (last - first).days + 1
        self.origin = datetime.combine(first, time.min, tzinfo=timezone.utc)
        self.day_seconds = np.arange(ndays) * SECONDS_PER_DAY
        self.days = [first + timedelta(days=i) for i in range(ndays)]
        base = Time(self.origin)
        self.lst_at_midnight = (base + self.day_seconds * u.s).sidereal_time("mean", longitude=site.lon).hour

        step = FORECAST_EPHEMERIS_STEP_S
        stop = ndays * SECONDS_PER_DAY + max_offset
        self.seconds = np.arange(ceil(stop / step) + 1) * step
        vectors = []
        # Limit the size of intermediate Astropy frame arrays for long searches.
        for batch in range(0, len(self.seconds), 12000):
            times = base + self.seconds[batch:batch + 12000] * u.s
            sun = get_body("sun", times, site, ephemeris="builtin")
            # Transform the sightline only, keeping the topocentric parallax.
            direction = SkyCoord(sun.data.represent_as(UnitSphericalRepresentation),
                                 frame=sun.frame.replicate_without_data()).icrs
            vectors.append(direction.cartesian.xyz.value.T)
        self.xyz = np.concatenate(vectors)

    def _vectors(self, offsets):
        step = FORECAST_EPHEMERIS_STEP_S
        lower = np.minimum((offsets / step).astype(int), len(self.xyz) - 2)
        fraction = ((offsets - self.seconds[lower]) / step)[..., None]
        vectors = self.xyz[lower] + fraction * (self.xyz[lower + 1] - self.xyz[lower])
        return vectors / np.linalg.norm(vectors, axis=-1, keepdims=True)

    def score(self, starts, offsets, positions):
        dots = np.einsum("...ij,ij->...i", self._vectors(starts[:, None] + offsets), positions)
        limiting = np.argmax(dots, axis=1)
        return dots[np.arange(len(starts)), limiting], limiting


def _utc_intervals(lst0, low, high, sidereal_rate):
    """Inclusive LST boundaries intersected with a single UTC calendar day."""
    seconds_per_sidereal_hour = 3600 / sidereal_rate
    phase = (low - lst0) % 24 * seconds_per_sidereal_hour
    span = (high - low) % 24 * seconds_per_sidereal_hour
    period = 24 * seconds_per_sidereal_hour
    for shift in (-period, 0, period):
        start = max(0.0, phase + shift)
        end = min(SECONDS_PER_DAY - 1e-3, phase + shift + span)
        if start <= end:
            yield start, end


def _strongest_windows(days):
    windows = []
    for i in range(len(days) - WINDOW_DAYS + 1):
        span = days[i:i + WINDOW_DAYS]
        if any(day["separation_deg"] is None for day in span):
            continue
        weakest = min(span, key=lambda day: day["separation_deg"])
        peak = max(span, key=lambda day: day["separation_deg"])
        windows.append({
            "from": span[0]["date"], "to": span[-1]["date"],
            "weakest": weakest, "peak": peak,
        })
    windows.sort(key=lambda w: (-w["weakest"]["separation_deg"], -w["peak"]["separation_deg"], w["from"]))
    return windows[:REPORT_WINDOWS]


def _search(grid, scans, low, high, limit, sidereal_rate):
    # Endpoints and at least one interior sample per scan. The 5-minute cap
    # also covers long tracks when shifting the complete scan sequence.
    samples = [_samples(s["start"], s["end"], min(300, s["duration"] / 2)) for s in scans]
    offsets = np.concatenate(samples)
    scan_index = np.repeat(np.arange(len(scans)), [len(values) for values in samples])
    coords = SkyCoord([scan["position"] for scan in scans], unit="deg")
    positions = coords.cartesian.xyz.value.T[scan_index]
    result = []
    for day, base, lst0 in zip(grid.days, grid.day_seconds, grid.lst_at_midnight):
        intervals = list(_utc_intervals(lst0, low, high, sidereal_rate))
        if not intervals:
            result.append({"date": day.isoformat(), "separation_deg": None})
            continue
        candidates = np.concatenate([_samples(a, b, FORECAST_START_STEP_S) for a, b in intervals])
        dots, limiting = grid.score(base + candidates, offsets, positions)
        best = int(np.argmin(dots))
        start = candidates[best]

        # Refine around the best coarse start in each allowed interval.
        fine_parts = []
        for first, last in intervals:
            inside = np.flatnonzero((candidates >= first) & (candidates <= last))
            winner = candidates[inside[np.argmin(dots[inside])]]
            fine_parts.append(_samples(max(first, winner - FORECAST_START_STEP_S),
                                       min(last, winner + FORECAST_START_STEP_S), FORECAST_REFINE_STEP_S))
        finer = np.concatenate(fine_parts)
        fine_dots, fine_limit = grid.score(base + finer, offsets, positions)
        refined = int(np.argmin(fine_dots))
        if fine_dots[refined] < dots[best]:
            start, dot, sample = finer[refined], fine_dots[refined], fine_limit[refined]
        else:
            dot, sample = dots[best], limiting[best]

        scan = scans[scan_index[sample]]
        separation = float(np.degrees(np.arccos(np.clip(dot, -1, 1))))
        result.append({
            "date": day.isoformat(),
            "start_utc": _utc_text(grid.origin + timedelta(seconds=float(base + start))),
            "source": scan["name"], "role": ROLE_LABELS[scan["role"]],
            "separation_deg": separation, "clearance_deg": separation - limit,
        })
    return {"days": result, "windows": _strongest_windows(result)}


def solar_review(epochs, prepared, dates, site, receiver_band, lst_hours, sidereal_rate):
    report = []
    searches_by_date_range = defaultdict(list)
    for epoch in epochs:
        file = epoch["file"]
        band = receiver_band(epoch["instrument"].get("band"))
        epoch_scans = prepared[file]
        rows, notes, future_scans, limit = _saved_scans(epoch_scans, band, site, epoch["simulation_lines"])
        search_dates = dates
        simulation_start = epoch_scans[2]
        if search_dates is None and simulation_start is not None:
            first = simulation_start.astimezone(timezone.utc).date()
            search_dates = (first, first + timedelta(days=DEFAULT_DATE_SPAN_DAYS))
        result = {
            "file": Path(file).name, "band": band, "limit_deg": limit, "scans": rows, "notes": notes,
            "violations": sum(row["status"] == "Violation" for row in rows),
            "unverified": sum(row["status"] == "Unverified" or bool(row["issue"]) for row in rows),
            "forecast_dates": [day.isoformat() for day in search_dates] if search_dates else None,
            "forecast": None, "forecast_issue": "",
        }
        low, high = lst_hours(epoch["lst_start"]), lst_hours(epoch["lst_start_end"])
        if search_dates is None:
            result["forecast_issue"] = "Date search unverified. Saved simulation start unavailable for the default date range."
        elif not future_scans:
            result["forecast_issue"] = "Date search unverified. A complete timed scan sequence and band are required."
        elif low is None or high is None:
            result["forecast_issue"] = "Date search unverified. Allowed start-LST window unavailable."
        else:
            searches_by_date_range[tuple(search_dates)].append((result, future_scans, low, high))
        report.append(result)

    for date_range, search_inputs in searches_by_date_range.items():
        max_offset = max(scan["end"] for _, scans, _, _ in search_inputs for scan in scans)
        grid = _SolarGrid(date_range, max_offset, site)
        for result, scans, low, high in search_inputs:
            result["forecast"] = _search(grid, scans, low, high, result["limit_deg"], sidereal_rate)
    return {"epochs": report, "dates": [d.isoformat() for d in dates] if dates else None}


def print_solar_summary(review):
    """Print the scan-level audit and the strongest date windows to the Markdown tee."""
    print("\n## Solar avoidance")
    print("Limits: UHF 15°, L/S 10°. Each completed scan uses the Sun at MeerKAT.")
    if dates := review["dates"]:
        print(f"Date search: {dates[0]} through {dates[1]} UTC, inclusive.")
    else:
        print(f"Default date search uses each epoch's saved simulation start date and the date "
              f"{DEFAULT_DATE_SPAN_DAYS} days later, inclusive in UTC.")
    print("Estimates based on saved scan offsets for OPT re-simulation. Each UTC date uses its best start "
          "inside the allowed LST window. Seven-day windows rank by the weakest daily result.")

    for epoch in review["epochs"]:
        print(f"\n### {epoch['file']} ({epoch['band']})")
        print(f"{len(epoch['scans'])} logged scans, {epoch['violations']} violations, {epoch['unverified']} unverified scans.")
        for note in epoch["notes"]:
            print(f"- {note}")
        if epoch["scans"]:
            print()
            print("| Source | Role | Closest UTC | Separation (°) | Limit (°) | Status |")
            print("|---|---|---|---:|---:|---|")
        for row in epoch["scans"]:
            name = row["source"].replace("|", r"\|")
            closest = row["closest_utc"] or "—"
            separation = f"{row['separation_deg']:.3f}" if row["separation_deg"] is not None else "—"
            limit = f"{row['limit_deg']:g}" if row["limit_deg"] is not None else "—"
            status = row["status"] + (f" (unverified input: {row['issue']})" if row["issue"] else "")
            print(f"| {name} | {row['role']} | {closest} | {separation} | {limit} | {status} |")
        if not dates and (date_range := epoch["forecast_dates"]):
            print(f"\nDate search: {date_range[0]} through {date_range[1]} UTC, inclusive.")
        if epoch["forecast_issue"]:
            print(f"\n{epoch['forecast_issue']}")
        if forecast := epoch["forecast"]:
            best = max((day for day in forecast["days"] if day["separation_deg"] is not None),
                       key=lambda day: day["separation_deg"], default=None)
            if best:
                print(f"\nBest date: {best['start_utc']} · {best['separation_deg']:.2f}° minimum · {best['source']} ({best['role']}).")
            else:
                print("\nNo allowable UTC starts in the requested range.")
            for window in forecast["windows"]:
                low, peak = window["weakest"], window["peak"]
                print(f"- {window['from']} to {window['to']}: weakest date {low['start_utc']} "
                      f"at {low['separation_deg']:.2f}° ({low['source']}); peak {peak['start_utc']} "
                      f"at {peak['separation_deg']:.2f}° ({peak['source']}).")
            if not forecast["windows"]:
                print("- No complete seven-day window in this date range.")
