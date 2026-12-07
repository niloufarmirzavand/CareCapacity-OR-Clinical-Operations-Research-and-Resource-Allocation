"""CSV loaders and writers for the scheduling side of CareCapacity-OR-Clinical-Operations-Research-and-Resource-Allocation."""

from __future__ import annotations

import csv
from datetime import date
from pathlib import Path
from typing import Iterable, List, Set, Union

from .scheduler import Machine, Patient, Schedule, StaffMember

PathLike = Union[str, Path]

_WEEKDAY = {"mon": 0, "tue": 1, "wed": 2, "thu": 3, "fri": 4, "sat": 5, "sun": 6}


def _parse_date(text: str) -> date:
    return date.fromisoformat(text.strip())


def _parse_dates(text: str) -> Set[date]:
    text = (text or "").strip()
    if not text:
        return set()
    return {_parse_date(t) for t in text.split(";") if t.strip()}


def _parse_weekdays(text: str) -> Set[int]:
    text = (text or "").strip().lower()
    if not text or text == "all":
        return {0, 1, 2, 3, 4}
    days = set()
    for tok in text.replace(",", ";").split(";"):
        tok = tok.strip()[:3]
        if tok not in _WEEKDAY:
            raise ValueError(f"Unknown weekday '{tok}'")
        days.add(_WEEKDAY[tok])
    return days


def _rows(path: PathLike) -> List[dict]:
    with open(path, newline="", encoding="utf-8") as fh:
        return [{k.strip(): (v or "").strip() for k, v in r.items()} for r in csv.DictReader(fh)]


def load_patients(path: PathLike) -> List[Patient]:
    out = []
    for i, r in enumerate(_rows(path), start=2):
        try:
            out.append(Patient(
                patient_id=r["patient_id"],
                site=r["site"],
                technique=r["technique"],
                capability=r["capability"],
                fractions=int(r["fractions"]),
                priority=r["priority"],
                sim_date=_parse_date(r["sim_date"]),
                slot_minutes=int(r["slot_minutes"]),
                planning_hours=float(r["planning_hours"]),
                target_wait_days=int(r["target_wait_days"]) if r.get("target_wait_days") else None,
            ))
        except (KeyError, ValueError) as exc:
            raise ValueError(f"{path}, line {i}: {exc}") from exc
    return out


def load_machines(path: PathLike) -> List[Machine]:
    return [Machine(
        machine_id=r["machine_id"],
        room=r["room"],
        capabilities={c.strip().upper() for c in r["capabilities"].split(";") if c.strip()},
        open_minutes=int(r["open_minutes"]),
        maintenance=_parse_dates(r.get("maintenance_dates", "")),
        booked_start_pct=float(r.get("booked_start_pct") or 0),
        booked_end_pct=float(r.get("booked_end_pct") or 0),
    ) for r in _rows(path)]


def load_staff(path: PathLike) -> List[StaffMember]:
    return [StaffMember(
        staff_id=r["staff_id"],
        role=r["role"].lower(),
        weekdays=_parse_weekdays(r.get("weekdays", "all")),
        hours_per_day=float(r.get("hours_per_day") or 8),
        leave=_parse_dates(r.get("leave_dates", "")),
    ) for r in _rows(path)]


def load_holidays(path: PathLike) -> Set[date]:
    p = Path(path)
    if not p.exists():
        return set()
    return {_parse_date(r["date"]) for r in _rows(p)}


def write_schedule(schedule: Schedule, path: PathLike) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = ["patient_id", "priority", "site", "technique", "fractions", "machine_id",
            "sim_date", "plan_ready", "first_fraction", "last_fraction", "wait_working_days",
            "target_wait_days", "within_target"]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for a in sorted(schedule.assignments,
                        key=lambda a: (a.start_day if a.start_day is not None else 10 ** 6,
                                       a.patient.patient_id)):
            p = a.patient
            ready = schedule.date_of(a.plan_ready_day) if a.plan_ready_day < len(schedule.calendar) else None
            w.writerow([
                p.patient_id, p.priority, p.site, p.technique, p.fractions, a.machine_id or "",
                p.sim_date.isoformat(),
                ready.isoformat() if ready else "after horizon",
                schedule.date_of(a.start_day).isoformat() if a.scheduled else "",
                schedule.date_of(a.end_day).isoformat() if a.scheduled else "",
                a.wait_days if a.scheduled else "",
                p.target_wait_days,
                "yes" if not a.breached else "no",
            ])
    return path


def write_rows(path: PathLike, header: Iterable[str], rows: Iterable[Iterable]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(list(header))
        for r in rows:
            w.writerow(list(r))
    return path
