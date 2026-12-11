# MeerKAT OPT Schedule Block Review 

This repository contains Python code and example inputs used to review
MeerKAT Open Time schedule blocks exported from the MeerKAT Observation
Planning Tool (OPT).

The workflow is run roughly once per year for the Open Time call, and this repo
exists so that future runs are reproducible and easy to repeat or hand over.

## What the script does

`check_opt_json.py`:

- Reads a **master proposal catalogue** in CSV format (`--master-csv`).
- Parses one or more **OPT simulation JSON epoch files** (`--epoch-json`).
- Tallies time spent on each science target and calibrator across epochs.
- Checks that every scheduled science target in the JSON files is present in
  the master catalogue.
- Rebuilds generated `found in` notes in the master CSV **in place** and
  preserves manual notes.
- Prints a human-readable summary of scan lengths and total project time.

## main script doc_string:
Audit Open Time proposal schedule blocks using JSON epoch files exported from the OPT.
The user must first 'simulate' each schedule block in the OPT and save the resulting JSON
files locally. These files contain the detailed observation sequence and timing information
needed for this analysis.

The script reads a master proposal target list in CSV format, then for each JSON epoch file:
it parses the simulation log embedded in each JSON, tallies target/calibrator scan
lengths across all epochs, and checks that every science target scheduled in the JSON
is listed in the master proposal catalogue (CSV). The catalogue file is updated in-place
with Notes describing which epoch(s) use each source.

Example:
```
    python check_opt_json.py \\
        --master-csv 2025/observations/testing/targets-SCI-20930220-YC-05.csv \\
        --epoch-json 2025/observations/testing/SCI-20930220-YC-05_*.json \\
        --show-target-scans
```

Automatic matches require coordinate agreement within 30 arcseconds by default.
Set `--match-tolerance-arcsec` to change the limit. Exact normalized names
take precedence, and a coordinate conflict on an exact name is reported for
review. A renamed pointing automatically matches only when exactly one
catalogue source is within tolerance. For intentional grouping, pass
`--source-map` a JSON file whose keys are renamed pointing names and whose
values are catalogue names. A mapping can approve a renamed pointing outside
the tolerance when the named catalogue source is unique and has valid coordinates.

## Interactive reviewer report

```bash
python check_opt_json.py \
    --master-csv targets.csv \
    --epoch-json 'epoch-*.json' \
    --show-all-scans \
    --plots
```

Open the link in `OPT_SBsummary.md` to view `OPT_SBsummary.html` offline.
Both files are written alongside the epoch JSONs. The CSV is updated in
place, so use a copy to preserve the input catalogue.

The report includes a UTC scan timeline with same-calibrator cadence, a
band-filtered RA–Dec map, start-LST windows, time budgets by block and band,
a nominal L-band/UHF integration heatmap, gain-calibrator separation, and
solar avoidance for saved scans and candidate dates.

With up to 10 epoch JSONs, the **Scan timeline** opens with a labeled row for
each file on a shared elapsed-time axis. Use the **Scheduling block** dropdown
to view one file at a time. With 11 or more files, the timeline opens on an
individual block.

With up to 10 epoch JSONs, the RA–Dec map opens with all pointings and available
half-power contours in the selected band. **Zoom to selection** fits the map to
those pointings and their associations. Clear it to include the full proposal
catalogue in the view. With 11 or more files, the map opens in the standard
**Overview**.

The RA–Dec **Pointing** dropdown also lists epoch JSONs and individual pointings.
Select an epoch to see its pointings, associations and available beam contours.
The band and scheduling block filters narrow the list. Marker toggles work in
the overview and epoch views. Selecting an individual pointing shows its offsets
and beam responses.

A dashed red line marks the 15° planning
guideline in the separation plot. [MeerKAT calibrator selection](https://github.com/ska-sa/astrokat/wiki/MeerKAT-calibrator-selection#creating-a-catalogue)

For an approved plan or PI-verified mapping, pass `--plot-config review.json`.
All sections of the configuration are optional. This example uses fictitious
pointing and source names.

```json
{
  "group_membership": {
    "UHF": {"Grouped pointing A": ["Source A", "Source B"]}
  },
  "allocation_hours": {
    "total": 8,
    "bands": {"UHF": 4},
    "blocks": {"epoch-1.json": 2}
  },
  "frequency_ranges_mhz": {
    "UHF": [580, 1015]
  }
}
```

Group members use the CSV `Source ID` column when present and the configured
name column otherwise. An explicit OPT target list in `member_source_ids`
(or `members`) is also accepted for that band. An empty list marks a known
group with unresolved membership. Conflicting lists are flagged for review.
Each confirmed member receives the full logged scan duration in the heatmap,
and the telescope budget counts the scan once. Proposal sources inside the
low-frequency half-power footprint are candidates until confirmed. The
pointing map shows the estimated response separately at the minimum, midpoint
and maximum frequencies.

The time budget uses OPT's elapsed seconds and completed tracks. Allocation
markers use supplied allocations in hours or an OPT `allocated_time_seconds`
field. The map uses the configured or exported frequency range when available
and otherwise derives it from the correlator settings or the nominal
digitised band. The circular half-power contours use the simplified
cosine-taper response from the [MeerKAT specifications](https://skaafrica.atlassian.net/wiki/spaces/ESDKB/pages/277315585).

The LST chart samples candidate start times and checks the timed scan
positions against the OPT horizon. For night-only or sunrise/sunset
constraints it uses the date in the simulation or requested UTC start and
the Sun's geometric horizon. The report uses bundled IERS data offline and
labels windows that rely on Earth-orientation predictions or estimates.

### Elevation limit

The audit flags each epoch JSON whose `horizon` differs from 15°. It also
checks whether any completed track in the saved simulation dips below 15°
at MeerKAT. Both summaries list the affected scans, their lowest elevation,
and when it occurred in UTC. Scans with missing times or pointing coordinates
are marked unverified.

### Solar avoidance

Each audit checks positive-duration science and calibrator tracks against
the Sun's apparent position at MeerKAT. The scan spans the logged tracking
duration ending at its OPT completion timestamp. Both endpoints are sampled,
and near-limit scans are sampled more finely. The limits are 15° for UHF
and 10° for L and S. The 10° S-band limit is the audit's review threshold.
Incomplete inputs are marked unverified. [MeerKAT solar separation specifications](https://skaafrica.atlassian.net/wiki/spaces/ESDKB/pages/277315585/MeerKAT%2Bspecifications#Solar-separation)

By default, each epoch searches from its saved simulation start date in UTC
through the same calendar date one year later, inclusive. A 29 February
start ends on 28 February the following year. A saved UTC start is required.
Use `--solar-date-range` to supply one inclusive UTC range for all epochs.

```bash
python check_opt_json.py --epoch-json 'epoch-*.json' --plots \
    --solar-date-range 2028-02-01 2028-03-31
```

The search samples allowed UTC starts at up to five-minute intervals and
refines near each day's best start. It checks the minimum Sun separation
over the shifted science and calibration scans, then ranks rolling
seven-day windows by their weakest daily result. Dates from
`obs_setup.avoid_dates` and `obs_setup.preferred_dates` appear below the
solar scan table and on the date plot. Avoid dates are excluded from
recommended UTC starts and seven-day windows. Preferred dates are
annotations and have no effect on solar clearance scores. A date in both
lists is excluded. The report accepts ISO dates and timestamps.

Predictions use saved scan offsets and an interpolated topocentric solar ephemeris.
Re-simulate candidate starts in OPT before scheduling.

## Dependencies

- Python 3.x
- `numpy`
- `pandas`
- `astropy`

Install them with:

```bash
pip install -r requirements.txt
```
