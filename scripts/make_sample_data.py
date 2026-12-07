#!/usr/bin/env python3
"""
Generate the synthetic sample data shipped in ``data/``.

Everything here is made up: patient IDs, dates and rosters are random draws
from distributions that look like a mid-sized radiation oncology department
(4 linacs, ~60 new starts over six weeks). No real patient information is used.

    python scripts/make_sample_data.py --seed 2027 --patients 60
"""

from __future__ import annotations

import argparse
import csv
import random
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

START = date(2027, 1, 4)              # first Monday of the planning horizon
HOLIDAYS = [date(2027, 1, 18), date(2027, 2, 15)]

# site -> list of (technique, capability, fractions, slot_minutes, planning_hours, weight)
CASE_MIX = {
    "prostate":   [("VMAT", "VMAT", 20, 14, 6.0, 0.7), ("IMRT7", "IMRT", 28, 20, 6.0, 0.3)],
    "breast":     [("3DCRT", "3D", 16, 12, 2.5, 0.6), ("IMRT5", "IMRT", 16, 18, 5.0, 0.4)],
    "head_neck":  [("VMAT", "VMAT", 35, 16, 8.0, 0.8), ("IMRT7", "IMRT", 35, 20, 8.0, 0.2)],
    "lung":       [("VMAT", "VMAT", 30, 14, 6.0, 0.6), ("SBRT", "SRS", 5, 30, 6.0, 0.4)],
    "brain":      [("VMAT", "VMAT", 30, 14, 6.0, 0.5), ("SRS", "SRS", 1, 45, 5.0, 0.5)],
    "bone_mets":  [("3DCRT", "3D", 5, 12, 1.0, 0.6), ("3DCRT", "3D", 1, 12, 1.0, 0.4)],
    "spine_mscc": [("3DCRT", "3D", 5, 12, 0.5, 1.0)],
}
SITE_WEIGHTS = {"prostate": 18, "breast": 22, "head_neck": 10, "lung": 14,
                "brain": 8, "bone_mets": 18, "spine_mscc": 4}
PRIORITY_BY_SITE = {
    "spine_mscc": [("emergent", 1.0)],
    "bone_mets": [("urgent", 0.7), ("emergent", 0.1), ("routine", 0.2)],
    "brain": [("urgent", 0.5), ("routine", 0.5)],
    "lung": [("urgent", 0.3), ("routine", 0.7)],
}


def weighted_choice(rng, items):
    total = sum(w for *_, w in items)
    r = rng.random() * total
    for it in items:
        r -= it[-1]
        if r <= 0:
            return it
    return items[-1]


def random_weekday(rng, lo: date, hi: date) -> date:
    while True:
        d = lo + timedelta(days=rng.randrange((hi - lo).days + 1))
        if d.weekday() < 5 and d not in HOLIDAYS:
            return d


def make_patients(rng, n):
    rows = []
    sites = list(SITE_WEIGHTS.items())
    for i in range(1, n + 1):
        site = weighted_choice(rng, [(s, w) for s, w in sites])[0]
        tech, cap, fx, slot, plan_h, _ = weighted_choice(rng, CASE_MIX[site])
        prio = weighted_choice(rng, PRIORITY_BY_SITE.get(site, [("routine", 0.85), ("urgent", 0.15)]))[0]
        if prio == "emergent":
            sim = random_weekday(rng, START, START + timedelta(days=30))
        else:
            sim = random_weekday(rng, START - timedelta(days=12), START + timedelta(days=24))
        rows.append({
            "patient_id": f"RT-{2700 + i:04d}",
            "site": site,
            "technique": tech,
            "capability": cap,
            "fractions": fx,
            "priority": prio,
            "sim_date": sim.isoformat(),
            "slot_minutes": slot,
            "planning_hours": plan_h,
            "target_wait_days": {"emergent": 1, "urgent": 7, "routine": 14}[prio],
        })
    rows.sort(key=lambda r: (r["sim_date"], r["patient_id"]))
    return rows


def make_machines():
    return [
        {"machine_id": "LINAC-1", "room": "Vault A", "capabilities": "3D;IMRT;VMAT;SRS",
         "open_minutes": 600, "maintenance_dates": "2027-01-13;2027-02-10",
         "booked_start_pct": 88, "booked_end_pct": 30},
        {"machine_id": "LINAC-2", "room": "Vault B", "capabilities": "3D;IMRT;VMAT",
         "open_minutes": 600, "maintenance_dates": "2027-01-20",
         "booked_start_pct": 85, "booked_end_pct": 25},
        {"machine_id": "LINAC-3", "room": "Vault C", "capabilities": "3D;IMRT;VMAT",
         "open_minutes": 540, "maintenance_dates": "2027-01-27",
         "booked_start_pct": 90, "booked_end_pct": 35},
        {"machine_id": "LINAC-4", "room": "Vault D", "capabilities": "3D;IMRT",
         "open_minutes": 480, "maintenance_dates": "2027-02-03",
         "booked_start_pct": 80, "booked_end_pct": 20},
    ]


def make_staff(rng):
    rows = []
    def leave(k):
        days = set()
        while len(days) < k:
            days.add(random_weekday(rng, START, START + timedelta(days=55)).isoformat())
        return ";".join(sorted(days))

    for i in range(1, 10):
        rows.append({"staff_id": f"RTT-{i:02d}", "role": "therapist", "weekdays": "all",
                     "hours_per_day": 8, "leave_dates": leave(rng.choice([0, 1, 2, 3]))})
    for i in range(1, 4):
        rows.append({"staff_id": f"PHY-{i:02d}", "role": "physicist",
                     "weekdays": "all" if i < 3 else "mon;wed;fri", "hours_per_day": 8,
                     "leave_dates": leave(rng.choice([0, 1, 2]))})
    for i in range(1, 5):
        rows.append({"staff_id": f"DOS-{i:02d}", "role": "dosimetrist",
                     "weekdays": "all" if i != 4 else "tue;wed;thu", "hours_per_day": 8,
                     "leave_dates": leave(rng.choice([0, 1, 2, 3]))})
    return rows


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path.relative_to(ROOT)} ({len(rows)} rows)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--patients", type=int, default=90)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    write(DATA / "patients.csv", make_patients(rng, args.patients))
    write(DATA / "machines.csv", make_machines())
    write(DATA / "staff.csv", make_staff(rng))
    write(DATA / "holidays.csv", [{"date": d.isoformat(), "name": n}
                                  for d, n in zip(HOLIDAYS, ["Holiday (Jan)", "Holiday (Feb)"])])


if __name__ == "__main__":
    main()
