"""Build the self-contained reviewer report from the audit's parsed inputs."""

from __future__ import annotations

import json
import math
import re
import warnings
from collections import defaultdict
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

import numpy as np
from astropy import units as u
from astropy.config.paths import set_temp_cache
from astropy.coordinates import AltAz, EarthLocation, HADec, PrecessedGeocentric, SkyCoord, get_sun
from astropy.time import Time
from astropy.utils import iers


# SARAO MeerKAT specifications and array centre. Use the digitised band edges.
BAND_RANGES = {"L": (856, 1712), "UHF": (544, 1088)}
MEERKAT = EarthLocation.from_geodetic(21.44301 * u.deg, -30.71296 * u.deg, 1086.6 * u.m)
SIDEREAL_RATE = 1.00273790935
ELEVATION_LIMIT_DEG = 15.0
ROLES = ("target", "gaincal", "bpcal", "polcal", "other")
ROLE_TAGS = {
    "target": "target", "gaincal": "gaincal", "bpcal": "bpcal", "bandpass": "bpcal",
    "fluxcal": "bpcal", "polcal": "polcal", "polarisation": "polcal", "polarization": "polcal",
}
LOG_LINE = re.compile(r"^(\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?)\s+-\s+(.+)$")
TRACK = re.compile(r"^Tracked (.+?) for (\d+(?:\.\d+)?) seconds?\b", re.I)
INIT = re.compile(r"^Initialising Track (.+?) for \d+(?:\.\d+)? sec", re.I)
ELAPSED = re.compile(r"\bTotal observation time\s+(\d+(?:\.\d+)?)\s+sec\b", re.I)


def band_name(value):
    label = str(value or "").strip().upper().replace("-BAND", "").strip()
    return {"U": "UHF", "L BAND": "L", "UHF BAND": "UHF"}.get(label, label or "Unknown")


def number(value):
    try:
        result = float(value)
    except (ValueError, TypeError, OverflowError):
        return None
    return result if math.isfinite(result) and not isinstance(value, bool) else None


def _object(value, name):
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be an object")
    return value


def read_config(path):
    def unique_keys(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("duplicate JSON keys")
        return result

    config = _object(json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_keys), "plot config")
    allowed = {"group_membership", "allocation_hours", "frequency_ranges_mhz"}
    if unknown := config.keys() - allowed:
        raise ValueError(f"unknown plot config fields: {', '.join(sorted(unknown))}")

    for band, group in _object(config.get("group_membership", {}), "group_membership").items():
        for pointing, members in _object(group, f"memberships for {band}").items():
            if not isinstance(members, list) or not all(isinstance(m, str) and m.strip() for m in members):
                raise ValueError(f"membership for {band} / {pointing} must be a list of source IDs")

    allocation = _object(config.get("allocation_hours", {}), "allocation_hours")
    if allocation.keys() - {"total", "bands", "blocks"}:
        raise ValueError("allocation_hours accepts total, bands and blocks")
    values = [allocation["total"]] if "total" in allocation else []
    for level in ("bands", "blocks"):
        values.extend(_object(allocation.get(level, {}), f"allocations for {level}").values())
    if any(number(value) is None or number(value) < 0 for value in values):
        raise ValueError("allocations must be non-negative hours")

    ranges = _object(config.get("frequency_ranges_mhz", {}), "frequency_ranges_mhz")
    for band, edges in ranges.items():
        if _frequency_edges(edges) is None:
            raise ValueError(f"frequency range for {band} must be [min, max] in MHz")
    return config


def _frequency_edges(values):
    if isinstance(values, (list, tuple)) and len(values) == 2:
        low, high = map(number, values)
        if low is not None and high is not None and 0 < low < high:
            return low, high
    return None


def _frequencies(instrument, band, ranges):
    edges = _frequency_edges(ranges.get(band)) or _frequency_edges(instrument.get("frequency_range_mhz"))
    centre = number(instrument.get("center_freq"))
    product = re.search(r"c(\d+(?:\.\d+)?)M", str(instrument.get("product", "")), re.I)
    width = number(instrument.get("bandwidth_mhz")) or (float(product[1]) if product else None)
    nominal = BAND_RANGES.get(band)
    if centre is None and nominal:
        centre = sum(nominal) / 2
    if not edges and centre and width:
        edges = _frequency_edges((centre - width / 2, centre + width / 2))
    if not edges and nominal and not instrument.get("center_freq") and not width:
        edges = nominal
    return [edges[0], sum(edges) / 2, edges[1]] if edges else []


def _beam_radius(frequency_mhz):
    """Radius of the circularised half-power contour, in degrees."""
    return math.sqrt(89.5 * 86.2) / 120 * 1000 / frequency_mhz


def _beam_response(separation, frequency_mhz):
    ratio = 1.189 * separation / (2 * _beam_radius(frequency_mhz))
    if math.isclose(ratio, 0.5, abs_tol=1e-8):
        return (math.pi / 4) ** 2
    return (math.cos(math.pi * ratio) / (1 - 4 * ratio ** 2)) ** 2


def _utc(value):
    if value:
        try:
            stamp = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
            if stamp.tzinfo is not None:
                return stamp
        except ValueError:
            pass
    return None


def _position(entry, parse_position):
    try:
        coord = parse_position(entry.get("ra", ""), entry.get("dec", ""))
        if np.isfinite(coord.ra.deg) and np.isfinite(coord.dec.deg):
            return [float(coord.ra.deg), float(coord.dec.deg)]
    except (TypeError, ValueError):
        pass
    return None


def _roles(tags):
    tagged = {ROLE_TAGS[tag.lower()] for tag in tags if tag.lower() in ROLE_TAGS}
    return [role for role in ROLES if role in tagged]


def _scan_records(epoch, targets, normalize):
    """Use track-completion timestamps and durations from OPT, ignoring zero-second setup tracks."""
    aliases = defaultdict(list)
    for index, target in enumerate(targets):
        for alias in {normalize(target["name"]), *(normalize(part) for part in target["name"].split("|"))} - {""}:
            aliases[alias].append(index)

    scans = []
    start = setup = elapsed = active = None
    for line in epoch["simulation_lines"]:
        record = LOG_LINE.match(line.strip())
        stamp, message = (_utc(record[1]), record[2]) if record else (None, line.strip())
        if message.lower() == "observation start up" and start is None:
            start = stamp
        elif message.lower() == "setting up telescope for observation" and setup is None:
            setup = stamp
        if duration := ELAPSED.search(message):
            elapsed = float(duration[1])
        if begin := INIT.match(message):
            active = begin[1]
        track = TRACK.match(message)
        if not track or float(track[2]) <= 0:
            continue

        name, duration = track[1].strip(), float(track[2])
        key = normalize(name)
        candidates = aliases.get(key, [])
        tagged = []
        if active:
            parts = active.split()
            for split in range(len(parts)):
                if normalize(" ".join(parts[split:])) == key:
                    tagged = _roles(re.findall(r"[A-Za-z_]+", " ".join(parts[:split])))
                    break
        active = None
        if tagged:
            matching_roles = [i for i in candidates if tagged[0] in targets[i]["roles"]]
            if matching_roles:
                candidates = matching_roles
        distinct = {(normalize(targets[i]["name"]), tuple(targets[i]["position"] or ())) for i in candidates}
        target_index = candidates[0] if len(distinct) == 1 else None
        roles = tagged or sorted({r for i in candidates for r in targets[i]["roles"]}, key=ROLES.index)
        role = roles[0] if roles else "other"
        if not tagged and len({tuple(targets[i]["roles"]) for i in candidates}) > 1:
            role = "other"
        scans.append({
            "name": name, "role": role, "roles": roles, "target": target_index,
            "duration": duration, "end_time": stamp,
        })

    start = start or setup
    origin = start or next(
        (scan["end_time"] - timedelta(seconds=scan["duration"]) for scan in scans if scan["end_time"]), None
    )
    for scan in scans:
        stamp = scan.pop("end_time")
        scan["end"] = (stamp - origin).total_seconds() if origin and stamp else None
        scan["start"] = scan["end"] - scan["duration"] if scan["end"] is not None else None
    return scans, start, origin, elapsed


def prepare_epoch_scans(epochs, parse_position, normalize):
    """Resolve OPT log scans once for the elevation and solar audits and interactive report."""
    prepared = {}
    for epoch in epochs:
        targets = [{
            "name": item["name"], "position": _position(item, parse_position),
            "roles": _roles(item["tags"]), "tags": item["tags"],
        } for item in epoch["targets"]]
        prepared[epoch["file"]] = (targets, *_scan_records(epoch, targets, normalize))
    return prepared


def _scans_with_coordinates(scans, targets):
    return [scan for scan in scans if scan["start"] is not None and scan["target"] is not None
            and targets[scan["target"]]["position"] is not None]


def _scan_elevation_minima(origin, scans, targets):
    """Check the endpoints and lower culmination of each fixed sky track."""
    coords = SkyCoord([targets[scan["target"]]["position"] for scan in scans], unit="deg")
    starts = np.array([scan["start"] for scan in scans])
    ends = np.array([scan["end"] for scan in scans])
    base_time = Time(origin)

    # A fixed source can reach a lower elevation between the endpoints at HA=180 degrees.
    first_frame = HADec(obstime=base_time + starts * u.s, location=MEERKAT)
    hour_angles = coords.transform_to(first_frame).ha.deg
    seconds_per_degree = 240 / SIDEREAL_RATE
    transit = np.minimum(starts + (180 - hour_angles) % 360 * seconds_per_degree, ends)

    # Correct the sidereal estimate using the topocentric hour angle at that time.
    transit_frame = HADec(obstime=base_time + transit * u.s, location=MEERKAT)
    transit_angles = coords.transform_to(transit_frame).ha.deg
    correction = (360 - transit_angles) % 360 - 180
    transit = np.clip(transit + correction * seconds_per_degree, starts, ends)
    offsets = np.column_stack((starts, transit, ends))
    frame = AltAz(obstime=base_time + offsets * u.s, location=MEERKAT)
    altitudes = coords[:, None].transform_to(frame).alt.deg
    minimum_indices = np.argmin(altitudes, axis=1)
    rows = np.arange(len(scans))
    return offsets[rows, minimum_indices], altitudes[rows, minimum_indices]


def _utc_at_offset(origin, seconds):
    return (origin + timedelta(seconds=float(seconds))).isoformat().replace("+00:00", "Z")


def elevation_review(epochs, prepared):
    """Audit each JSON horizon and the actual UTC tracks in its saved simulation."""
    review = {}
    for epoch in epochs:
        horizon_configured = "horizon" in epoch
        horizon = number(epoch.get("horizon"))
        horizon_issue = None
        if horizon is None:
            horizon_issue = "Invalid JSON horizon" if horizon_configured else "Missing JSON horizon"
        targets, scans, _, origin, _ = prepared[epoch["file"]]
        checked_scans = _scans_with_coordinates(scans, targets)
        result = {
            "horizon": horizon, "horizon_issue": horizon_issue,
            "horizon_differs": horizon_configured and horizon != ELEVATION_LIMIT_DEG,
            "scan_count": len(scans), "checked_scan_count": len(checked_scans),
            "lowest_elevation": None, "violations": [],
        }
        if checked_scans:
            origin = origin.astimezone(timezone.utc)
            offsets, minima = _scan_elevation_minima(origin, checked_scans, targets)
            result["lowest_elevation"] = float(minima.min())
            result["violations"] = [{
                "name": scan["name"],
                "start": _utc_at_offset(origin, scan["start"]),
                "end": _utc_at_offset(origin, scan["end"]),
                "minimum_utc": _utc_at_offset(origin, offset),
                "minimum_elevation": float(minimum),
            } for scan, offset, minimum in zip(checked_scans, offsets, minima) if minimum < ELEVATION_LIMIT_DEG]
        review[epoch["file"]] = result
    return review


def _separation(a, b):
    return float(SkyCoord(*a, unit="deg").separation(SkyCoord(*b, unit="deg")).deg)


def _brackets(scans, targets, normalize):
    next_gain = {}
    following = None
    for i in reversed(range(len(scans))):
        if scans[i]["role"] == "gaincal":
            following = i
        elif scans[i]["role"] == "other":
            following = None
        elif scans[i]["role"] == "target":
            next_gain[i] = following

    previous = None
    bracket_rows = {}
    for i, scan in enumerate(scans):
        if scan["role"] == "gaincal":
            previous = i
            continue
        if scan["role"] == "other":
            previous = None
        if scan["role"] != "target":
            continue
        following = next_gain[i]
        if previous is None or following is None:
            scan["bracket_status"] = "Missing preceding or following gain scan"
            continue
        before, after = scans[previous], scans[following]
        first, last = before["target"], after["target"]
        first_name = targets[first]["name"] if first is not None else before["name"]
        last_name = targets[last]["name"] if last is not None else after["name"]
        different_position = first is not None and last is not None and targets[first]["position"] != targets[last]["position"]
        if normalize(first_name) != normalize(last_name) or different_position:
            scan["bracket_status"] = f"Different gain calibrators: {before['name']} / {after['name']}"
            continue

        row = bracket_rows.setdefault((previous, following), {
            "gain": before["name"], "before": previous, "after": following, "scans": [],
            "cadence": after["start"] - before["start"]
            if before["start"] is not None and after["start"] is not None else None,
        })
        row["scans"].append(i)
        scan["bracket"] = len(bracket_rows) - 1
        target_index = scan["target"]
        if target_index is not None and first is not None:
            a, b = targets[target_index]["position"], targets[first]["position"]
            if a and b:
                scan["separation"] = _separation(a, b)
    return list(bracket_rows.values())


def _lst_hours(value):
    if not value:
        return None
    try:
        parts = [float(part) for part in str(value).split(":")]
        if len(parts) in (1, 2, 3) and 0 <= parts[0] <= 24 and all(0 <= p < 60 for p in parts[1:]):
            hours = sum(part / 60 ** i for i, part in enumerate(parts))
            return hours % 24 if hours <= 24 else None
    except ValueError:
        pass
    return None


def _enabled(value):
    return str(value).strip().lower() in {"true", "1", "yes", "y", "t"}


def _runs(edges, flags):
    ranges = []
    for i, flag in enumerate(flags):
        if flag:
            if i and flags[i - 1]:
                ranges[-1][1] = float(edges[i + 1])
            else:
                ranges.append([float(edges[i]), float(edges[i + 1])])
    return ranges


def _note_earth_orientation(notes, times):
    _, status = times.get_delta_ut1_utc(return_status=True)
    estimates = (
        (np.any(status == iers.FROM_IERS_A_PREDICTION), "Earth orientation uses bundled IERS predictions."),
        (np.any(status < 0), "Dates outside the bundled IERS range use the nearest available Earth-orientation values."),
    )
    for used, note in estimates:
        if used and note not in notes:
            notes.append(note)


def _window(epoch, scans, targets, start, elapsed):
    """Sample possible start times at most five sidereal minutes apart."""
    low, high = _lst_hours(epoch["lst_start"]), _lst_hours(epoch["lst_start_end"])
    anchor = start or _utc(epoch["desired_start_time"])
    minimum = number(epoch.get("horizon"))
    if minimum is None:
        minimum = number(epoch["obs_setup"].get("minimum_elevation_deg"))
    night = _enabled(epoch["obs_setup"].get("mandatory_night_obs"))
    crossing = _enabled(epoch["obs_setup"].get("avoid_sunrise_sunset"))
    result = {
        "start": low, "end": high, "simulated": None, "utc": start.isoformat() if start else None,
        "date": anchor.date().isoformat() if anchor else None, "elevation": [], "solar": [],
        "horizon": minimum, "notes": [],
    }
    if anchor:
        anchor_time = Time(anchor)
        anchor_lst = float(anchor_time.sidereal_time("mean", longitude=MEERKAT.lon).hour)
        _note_earth_orientation(result["notes"], anchor_time)
        if start:
            result["simulated"] = anchor_lst
    if low is None or high is None:
        result["notes"].append("Start-LST limits unavailable.")
        return result

    span = (high - low) % 24
    count = max(1, math.ceil(span * 12))
    edges = np.linspace(low, low + span, count + 1)
    centres = (edges[:-1] + edges[1:]) / 2
    result["wrap"] = high < low
    complete = _scans_with_coordinates(scans, targets)
    if minimum is None or not complete or not start:
        result["notes"].append("Elevation check requires the OPT horizon, simulated start and timed scan coordinates.")
    else:
        if len(complete) != len(scans):
            result["notes"].append(f"Elevation check covers {len(complete)} of {len(scans)} scans with timestamps and coordinates.")
        coords = SkyCoord([targets[s["target"]]["position"] for s in complete], unit="deg")
        coords = coords.transform_to(PrecessedGeocentric(equinox=anchor_time))
        offsets = np.array([[s["start"], (s["start"] + s["end"]) / 2, s["end"]] for s in complete])
        declinations = coords.dec.rad[None, :, None]
        hour_angles = np.deg2rad(15 * (centres[:, None, None] + offsets * SIDEREAL_RATE / 3600) - coords.ra.deg[None, :, None])
        latitude = MEERKAT.lat.rad
        altitude = np.rad2deg(np.arcsin(np.clip(
            np.sin(latitude) * np.sin(declinations) + np.cos(latitude) * np.cos(declinations) * np.cos(hour_angles),
            -1, 1,
        )))
        result["elevation"] = _runs(edges, np.any(altitude < minimum, axis=(1, 2)))
        result["lowest_elevation"] = float(altitude.min())

    if not (night or crossing):
        result["notes"].append("No night or sunrise/sunset restriction supplied.")
    elif anchor is None or elapsed is None:
        result["notes"].append("Date-specific solar check unavailable without a UTC date and elapsed duration.")
    else:
        offset = (anchor_lst - low) % 24
        start_delta = -offset if offset <= span else (low - anchor_lst + 12) % 24 - 12
        starts = start_delta + centres - low
        scan_offsets = np.linspace(0, elapsed * SIDEREAL_RATE / 3600, max(2, math.ceil(elapsed / 300) + 1))
        times = anchor_time + (starts[:, None] + scan_offsets) / SIDEREAL_RATE * u.hour
        _note_earth_orientation(result["notes"], times)
        solar = get_sun(times).transform_to(AltAz(obstime=times, location=MEERKAT)).alt.deg
        above, below = solar.max(axis=1) >= 0, solar.min(axis=1) <= 0
        result["solar"] = _runs(edges, above if night else (above & below))
        if not result["solar"]:
            result["notes"].append(f"No solar conflicts sampled for {result['date']}.")
        if crossing:
            result["notes"].append("Sunrise/sunset uses geometric horizon crossings. No avoidance buffer was supplied.")
    if not start:
        result["notes"].append("Simulated UTC start unavailable.")
    return result


def _members(value, normalize):
    if not isinstance(value, list):
        return None
    if not all(isinstance(source, str) and normalize(source) for source in value):
        return None
    return sorted({normalize(source) for source in value})


def _pointing_links(position, frequencies, catalogue, separations, direct, group, override):
    if group:
        included = group
        kind = "confirmed"
    elif direct is not None:
        included = {direct}
        kind = "direct"
    else:
        included = set()
        kind = "confirmed"
    links = []
    for index in sorted(included):
        offset = separations[index] if separations is not None else None
        links.append(_link(index, kind, offset, frequencies))
    if direct is None and position and frequencies and separations is not None:
        radius = _beam_radius(frequencies[0])
        candidates = [i for i in range(len(catalogue)) if i not in included and separations[i] <= radius]
        for index in sorted(candidates, key=separations.__getitem__):
            links.append(_link(index, "candidate", separations[index], frequencies))
    if override is not None and override not in {link["source"] for link in links}:
        offset = separations[override] if separations is not None else None
        links.append(_link(override, "candidate", offset, frequencies))
    return links


def _link(index, kind, offset, frequencies):
    if offset is not None:
        offset = float(offset) if math.isfinite(offset) else None
    return {
        "source": index, "kind": kind, "offset_arcmin": offset * 60 if offset is not None else None,
        "response": [_beam_response(offset, f) for f in frequencies] if offset is not None else [],
    }


def _separations(position, positions):
    return SkyCoord(*position, unit="deg").separation(positions).deg if position else None


def _budget(block, config):
    allocated = config.get("blocks", {}).get(block["file"])
    if allocated is None:
        value = number(block["allocation_seconds"])
        allocated = value / 3600 if value is not None and value >= 0 else None
    seconds = {role: 0.0 for role in ROLES}
    for scan in block["scans"]:
        seconds[scan["role"]] += scan["duration"]
    elapsed = block["elapsed"]
    remaining = elapsed - sum(seconds.values()) if elapsed is not None else None
    issues = []
    if elapsed is None:
        issues.append("OPT total observation time unavailable.")
    if not block["scans"]:
        issues.append("Completed tracks unavailable. Scan breakdown unresolved.")
        remaining = None
    if remaining is not None and remaining < -0.01:
        issues.append("Tracked duration exceeds the OPT elapsed total.")
        remaining = None
    if seconds["other"]:
        issues.append("Some track roles are unresolved.")
    return {
        **seconds, "remaining": max(0, remaining) if remaining is not None else None,
        "total": elapsed, "allocation": number(allocated), "notes": issues,
    }


def build_report_data(project, epochs, source_check, requested_seconds, config, parse_position, normalize, prepared=None):
    if prepared is None:
        prepared = prepare_epoch_scans(epochs, parse_position, normalize)
    catalogue = source_check.get("plot_catalogue", [])
    lookup = defaultdict(list)
    for i, source in enumerate(catalogue):
        if key := normalize(source["id"]):
            lookup[key].append(i)
    catalogue_positions = SkyCoord(
        [source["position"][0] if source["position"] else np.nan for source in catalogue],
        [source["position"][1] if source["position"] else np.nan for source in catalogue],
        unit="deg",
    )
    match_by_pointing = {
        (match["file"], normalize(match["name"]), match["ra"], match["dec"]): match
        for match in source_check.get("plot_matches", [])
    }
    match_issues = {
        (issue["file"], normalize(issue["name"]), issue["ra"], issue["dec"]): issue["reason"]
        for issue in source_check.get("unmatched_epoch_target_details", [])
    }
    configured_groups = {}
    seen_groups = set()
    notes = []
    for band, entries in config.get("group_membership", {}).items():
        for pointing, members in entries.items():
            key = band_name(band), normalize(pointing)
            resolved = _members(members, normalize)
            if key in configured_groups and configured_groups[key] != resolved:
                notes.append(f"Conflicting configured membership for {key[0]} / {pointing}.")
                resolved = None
            configured_groups[key] = resolved
    opt_groups = defaultdict(list)
    for epoch in epochs:
        band = band_name(epoch["instrument"].get("band"))
        for target in epoch["targets"]:
            if target.get("member_source_ids") is not None:
                key = (band, normalize(target["name"]))
                opt_groups[key].append(_members(target["member_source_ids"], normalize))
    known_group_names = {key for _, key in configured_groups.keys() | opt_groups.keys()}
    ranges = {band_name(band): edges for band, edges in config.get("frequency_ranges_mhz", {}).items()}
    allocations = config.get("allocation_hours", {})
    band_allocations = {band_name(band): number(value) for band, value in allocations.get("bands", {}).items()}

    blocks = []
    pointings = []
    coverage = [defaultdict(lambda: {"seconds": 0, "unresolved": set()}) for _ in catalogue]
    for epoch in epochs:
        instrument = epoch["instrument"]
        band = band_name(instrument.get("band"))
        frequencies = _frequencies(instrument, band, ranges)
        targets, scans, start, origin, elapsed = prepared[epoch["file"]]
        brackets = _brackets(scans, targets, normalize)
        block = {
            "index": len(blocks), "file": Path(epoch["file"]).name, "band": band,
            "description": epoch["description"], "frequencies": frequencies,
            "beam_radii": [_beam_radius(f) for f in frequencies],
            "scans": scans, "brackets": brackets, "elapsed": elapsed,
            "start_utc": start.isoformat() if start else None,
            "timeline_origin": origin.isoformat() if origin else None,
            "allocation_seconds": number(epoch.get("allocated_time_seconds")),
        }
        if block["allocation_seconds"] is None:
            block["allocation_seconds"] = number(epoch["obs_setup"].get("allocated_time_seconds"))
        block["budget"] = _budget(block, allocations)
        block["window"] = _window(epoch, scans, targets, start, elapsed)
        blocks.append(block)

        scans_by_target = defaultdict(list)
        for index, scan in enumerate(scans):
            if scan["role"] == "target":
                scans_by_target[scan["target"]].append(index)
        block["unknown_science_seconds"] = sum(scans[i]["duration"] for i in scans_by_target.get(None, []))

        grouped_targets = {}
        for i, (item, target) in enumerate(zip(epoch["targets"], targets)):
            if "target" not in target["roles"]:
                continue
            key = normalize(item["name"])
            signature = key, item["ra"], item["dec"]
            grouped_targets.setdefault(signature, []).append(i)

        for signature, indexes in grouped_targets.items():
            key, ra, dec = signature
            target = targets[indexes[0]]
            position = target["position"]
            pair = (band, key)
            opt_members = opt_groups.get(pair, [])
            if pair in configured_groups:
                seen_groups.add(pair)
            supplied = configured_groups.get(pair)
            approval = "Reviewer configuration"
            problems = []
            if opt_members:
                if opt_members[0] is None or any(members != opt_members[0] for members in opt_members):
                    problems.append("Conflicting or invalid OPT member lists.")
                elif pair in configured_groups and opt_members[0] != supplied:
                    problems.append("OPT and configured member lists disagree.")
                elif pair not in configured_groups:
                    supplied = opt_members[0]
                    approval = "OPT member list"

            members = set()
            if not problems:
                for source in supplied or []:
                    candidates = lookup[source]
                    if len(candidates) == 1:
                        members.add(candidates[0])
                    else:
                        problems.append(f"Catalogue source ID {source!r} is missing or ambiguous.")

            match = match_by_pointing.get((epoch["file"], key, ra, dec))
            direct = override = None
            if match and match["mapped"]:
                override = match["catalogue_index"]
            elif match and key not in known_group_names:
                direct = match["catalogue_index"]
            separations = _separations(position, catalogue_positions)
            links = _pointing_links(position, frequencies, catalogue, separations, direct, members, override)
            track_ids = [i for index in indexes for i in scans_by_target[index]]
            seconds = sum(scans[i]["duration"] for i in track_ids)
            if direct is None and not members and not problems:
                problems.append("Band-specific group membership or a coordinate match is unavailable.")
                if issue := match_issues.get((epoch["file"], key, ra, dec)):
                    problems.append(issue[0].upper() + issue[1:] + ".")
            if not track_ids:
                problems.append("No completed scan identified in the simulation log.")
            if not position:
                problems.append("Pointing coordinates unavailable.")
            if not frequencies:
                problems.append("Frequency range unavailable. Beam response and footprint candidates unavailable.")
            for link in links:
                cell = coverage[link["source"]][band]
                if link["kind"] == "candidate" or not track_ids:
                    cell["unresolved"].add(target["name"])
                else:
                    cell["seconds"] += seconds
            pointings.append({
                "name": target["name"], "position": position, "block": block["index"], "band": band,
                "links": links, "seconds": seconds, "scan_count": len(track_ids),
                "status": "Confirmed members" if members else "Direct match" if direct is not None else "Unresolved",
                "membership_source": approval if members else None, "notes": problems,
            })

    for band, key in sorted(configured_groups.keys() - seen_groups):
        notes.append(f"Configured pointing {key!r} does not appear in {band}.")
    if not catalogue:
        notes.append("Proposal catalogue unavailable. Source associations and target coverage are unresolved.")
    elif invalid := sum(source["position"] is None for source in catalogue):
        notes.append(f"{invalid} catalogue sources lack usable coordinates.")
    for source, cells in zip(catalogue, coverage):
        source["coverage"] = {
            band: {"seconds": cell["seconds"], "unresolved": sorted(cell["unresolved"])}
            for band, cell in cells.items()
        }
    budgets = [block["budget"] for block in blocks]
    total = sum(budget["total"] or 0 for budget in budgets)
    return {
        "project": project, "blocks": blocks, "catalogue": catalogue, "pointings": pointings,
        "notes": notes, "requested_science_seconds": requested_seconds,
        "science_seconds": sum(budget["target"] for budget in budgets),
        "elapsed_seconds": total, "blocks_with_elapsed": sum(budget["total"] is not None for budget in budgets),
        "bands": sorted({block["band"] for block in blocks}),
        "allocation_hours": {"total": number(allocations.get("total")), "bands": band_allocations},
    }


@contextmanager
def offline_ephemeris():
    with TemporaryDirectory() as cache, set_temp_cache(cache), warnings.catch_warnings(record=True) as notices:
        # Allow bundled predictions in offline mode even when they are past the refresh age.
        with iers.conf.set_temp("auto_download", False), iers.conf.set_temp("auto_max_age", None):
            with iers.conf.set_temp("iers_degraded_accuracy", "ignore"):
                yield notices


def write_report(path, project, epochs, source_check, requested_seconds, config, parse_position, normalize,
                 prepared=None, solar=None, elevation=None):
    with offline_ephemeris() as notices:
        if prepared is None:
            prepared = prepare_epoch_scans(epochs, parse_position, normalize)
        if elevation is None:
            elevation = elevation_review(epochs, prepared)
        report = build_report_data(project, epochs, source_check, requested_seconds, config, parse_position, normalize, prepared)
    report["elevation"] = {
        "limit_deg": ELEVATION_LIMIT_DEG,
        "epochs": [{"file": Path(epoch["file"]).name, **elevation[epoch["file"]]} for epoch in epochs],
    }
    if solar is not None:
        report["solar"] = solar
    if any("polar motion" in str(notice.message) or "IERS" in str(notice.message) for notice in notices):
        report["notes"].append("Sidereal and solar calculations use offline Earth-orientation estimates outside the bundled data range.")
    data = json.dumps(report, ensure_ascii=True, allow_nan=False).replace("<", r"\u003c")
    template = Path(__file__).with_name("opt_review_report.html").read_text(encoding="utf-8")
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as file:
            temporary = Path(file.name)
            file.write(template.replace("<!-- REPORT_DATA -->", data, 1))
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
