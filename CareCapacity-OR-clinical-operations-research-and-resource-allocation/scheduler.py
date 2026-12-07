"""
Resource-aware scheduling.

The problem
-----------
After CT simulation every patient goes through two queues before treatment:

    simulation -> dosimetry (plan is built) -> physics check -> daily fractions

Each queue is limited by people and equipment:

* dosimetrists have a fixed number of planning hours per day,
* physicists can only check a handful of new plans per day,
* a linac needs two radiation therapists on duty to run,
* a linac only delivers the techniques it is commissioned for,
* a linac has a fixed number of open minutes per day (and goes down for QA/service),
* once started, a course must run on consecutive working days on the same machine.

The goal is to start everyone as soon as possible, but *especially* the
emergent and urgent patients, while never overbooking a machine.

The approach
------------
1. Dosimetry is simulated day by day in priority order -> earliest start per patient.
2. A *decoder* turns any patient ordering into a feasible schedule: patients are
   placed one at a time at the earliest (start day, machine) where every
   fraction fits. A sliding-window trick makes the feasibility check vectorised.
3. Simulated annealing searches over orderings to minimise a weighted cost of
   waiting days, target-wait breaches and machine imbalance.

Baselines (first-come-first-served and plain priority order) are produced with
the same decoder so the comparison is apples-to-apples.
"""

from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np


PRIORITY_RANK = {"emergent": 0, "urgent": 1, "routine": 2}
PRIORITY_WEIGHT = {"emergent": 40.0, "urgent": 8.0, "routine": 1.0}
DEFAULT_TARGET_WAIT = {"emergent": 1, "urgent": 7, "routine": 14}   # working days


# --------------------------------------------------------------------------
# Data model
# --------------------------------------------------------------------------
@dataclass
class Patient:
    patient_id: str
    site: str
    technique: str
    capability: str
    fractions: int
    priority: str
    sim_date: date
    slot_minutes: int
    planning_hours: float
    target_wait_days: Optional[int] = None

    def __post_init__(self):
        self.priority = self.priority.strip().lower()
        if self.priority not in PRIORITY_RANK:
            raise ValueError(f"{self.patient_id}: unknown priority '{self.priority}'")
        if self.target_wait_days is None:
            self.target_wait_days = DEFAULT_TARGET_WAIT[self.priority]


@dataclass
class Machine:
    machine_id: str
    room: str
    capabilities: Set[str]
    open_minutes: int
    maintenance: Set[date] = field(default_factory=set)
    # Share of the day already taken by patients who are mid-course when the
    # horizon opens. It tapers linearly as those courses finish.
    booked_start_pct: float = 0.0
    booked_end_pct: float = 0.0

    def booked_fraction(self, j: int, horizon: int) -> float:
        if horizon <= 1:
            return self.booked_start_pct / 100.0
        t = j / (horizon - 1)
        return ((1 - t) * self.booked_start_pct + t * self.booked_end_pct) / 100.0

    def can_deliver(self, capability: str) -> bool:
        return capability in self.capabilities


@dataclass
class StaffMember:
    staff_id: str
    role: str                    # therapist | physicist | dosimetrist
    weekdays: Set[int]           # 0 = Monday ... 4 = Friday
    hours_per_day: float = 8.0
    leave: Set[date] = field(default_factory=set)

    def available(self, d: date) -> bool:
        return d.weekday() in self.weekdays and d not in self.leave


@dataclass
class SchedulerConfig:
    start_date: date
    horizon_days: int = 60                 # working days
    holidays: Set[date] = field(default_factory=set)
    therapists_per_machine: int = 2
    plan_checks_per_physicist: int = 3
    dosimetry_efficiency: float = 0.75     # share of a dosimetrist's day spent planning
    emergent_same_day: bool = True         # emergent cases skip full planning (clinical setup)
    breach_penalty: float = 25.0
    unscheduled_penalty: float = 5000.0
    balance_weight: float = 2.0
    seed: int = 7


@dataclass
class Assignment:
    patient: Patient
    machine_id: Optional[str]
    plan_ready_day: int
    earliest_day: int
    start_day: Optional[int]
    end_day: Optional[int]
    sim_day: int

    @property
    def scheduled(self) -> bool:
        return self.start_day is not None

    @property
    def wait_days(self) -> Optional[int]:
        """Working days from simulation to first fraction."""
        return None if self.start_day is None else self.start_day - self.sim_day

    @property
    def breached(self) -> bool:
        return (not self.scheduled) or self.wait_days > self.patient.target_wait_days


@dataclass
class Schedule:
    method: str
    calendar: List[date]
    machines: List[Machine]
    assignments: List[Assignment]
    capacity: np.ndarray           # minutes, machines x days (horizon only)
    used: np.ndarray               # minutes, machines x days (horizon only)
    cost: float
    runtime_s: float = 0.0
    cost_trace: List[float] = field(default_factory=list)

    def date_of(self, day: Optional[int]) -> Optional[date]:
        if day is None:
            return None
        if day < len(self.calendar):
            return self.calendar[day]
        # extrapolate past the horizon on weekdays
        d = self.calendar[-1]
        extra = day - len(self.calendar) + 1
        while extra:
            d += timedelta(days=1)
            if d.weekday() < 5:
                extra -= 1
        return d


# --------------------------------------------------------------------------
# Calendar / capacity
# --------------------------------------------------------------------------
def working_days(start: date, n: int, holidays: Iterable[date] = ()) -> List[date]:
    hol = set(holidays)
    out, d = [], start
    while len(out) < n:
        if d.weekday() < 5 and d not in hol:
            out.append(d)
        d += timedelta(days=1)
    return out


def day_index(calendar: Sequence[date], d: date) -> int:
    """Index of the first working day on/after d (negative if before the horizon)."""
    if d < calendar[0]:
        # count working days backwards so overdue patients keep their history
        n, cur = 0, calendar[0]
        while cur > d:
            cur -= timedelta(days=1)
            if cur.weekday() < 5:
                n -= 1
        return n
    for i, c in enumerate(calendar):
        if c >= d:
            return i
    return len(calendar)


class CapacityModel:
    """Turns machines + staff rosters into per-day capacities."""

    def __init__(self, machines: List[Machine], staff: List[StaffMember], cfg: SchedulerConfig):
        self.machines = machines
        self.staff = staff
        self.cfg = cfg
        self.calendar = working_days(cfg.start_date, cfg.horizon_days, cfg.holidays)

        D, M = len(self.calendar), len(machines)
        self.machine_minutes = np.zeros((M, D), dtype=float)
        self.new_start_slots = np.zeros(D, dtype=int)
        self.dosimetry_hours = np.zeros(D, dtype=float)
        self.staffed_machines = np.zeros(D, dtype=int)
        self.notes: List[str] = []

        # versatile machines are kept open first when therapists are short
        keep_order = sorted(range(M), key=lambda i: (-len(machines[i].capabilities), i))

        for j, d in enumerate(self.calendar):
            on_duty = [s for s in staff if s.available(d)]
            therapists = sum(1 for s in on_duty if s.role == "therapist")
            physicists = sum(1 for s in on_duty if s.role == "physicist")
            dosimetry = sum(s.hours_per_day for s in on_duty if s.role == "dosimetrist")

            can_run = therapists // cfg.therapists_per_machine
            running = 0
            for i in keep_order:
                m = machines[i]
                if d in m.maintenance:
                    continue
                if running < can_run:
                    booked = m.booked_fraction(j, D)
                    # round down to whole 5-minute blocks like a real booking grid
                    self.machine_minutes[i, j] = 5 * np.floor(m.open_minutes * (1 - booked) / 5)
                    running += 1
            self.staffed_machines[j] = running
            if running < sum(1 for m in machines if d not in m.maintenance):
                self.notes.append(f"{d.isoformat()}: only {therapists} therapists -> "
                                  f"{running} of {M} linacs staffed")
            self.new_start_slots[j] = physicists * cfg.plan_checks_per_physicist
            self.dosimetry_hours[j] = dosimetry * cfg.dosimetry_efficiency


# --------------------------------------------------------------------------
# Dosimetry queue
# --------------------------------------------------------------------------
def simulate_dosimetry(patients: List[Patient], cap: CapacityModel) -> Dict[str, Tuple[int, int]]:
    """Return {patient_id: (sim_day, plan_ready_day)} using a priority queue."""
    cal = cap.calendar
    D = len(cal)
    remaining = {}
    sim_day = {}
    ready: Dict[str, int] = {}

    for p in patients:
        s = day_index(cal, p.sim_date)
        sim_day[p.patient_id] = s
        if p.priority == "emergent" and cap.cfg.emergent_same_day:
            ready[p.patient_id] = max(s, 0)
        else:
            remaining[p.patient_id] = p.planning_hours

    order = sorted((p for p in patients if p.patient_id in remaining),
                   key=lambda p: (PRIORITY_RANK[p.priority], p.sim_date, p.patient_id))

    for j in range(D):
        hours = cap.dosimetry_hours[j]
        for p in order:
            pid = p.patient_id
            if pid in ready or sim_day[pid] > j or hours <= 1e-9:
                continue
            take = min(hours, remaining[pid])
            remaining[pid] -= take
            hours -= take
            if remaining[pid] <= 1e-9:
                ready[pid] = j
    # Anything still open at the horizon finishes "later"; push it to the end.
    for p in order:
        ready.setdefault(p.patient_id, D)
    return {pid: (sim_day[pid], ready[pid]) for pid in sim_day}


# --------------------------------------------------------------------------
# Decoder + search
# --------------------------------------------------------------------------
class ScheduleBuilder:
    def __init__(self, patients: List[Patient], machines: List[Machine],
                 staff: List[StaffMember], cfg: SchedulerConfig):
        if not patients:
            raise ValueError("No patients to schedule")
        self.patients = patients
        self.machines = machines
        self.cfg = cfg
        self.cap = CapacityModel(machines, staff, cfg)
        self.D = len(self.cap.calendar)
        self.tail = max(p.fractions for p in patients) + 5

        times = simulate_dosimetry(patients, self.cap)
        self.sim_day = np.array([times[p.patient_id][0] for p in patients])
        self.ready_day = np.array([times[p.patient_id][1] for p in patients])
        # Physics checks the plan the day after it is finished (same day for emergent)
        self.earliest = np.array([
            max(0, r if p.priority == "emergent" else r + 1)
            for p, r in zip(patients, self.ready_day)
        ])
        self.eligible = [
            [i for i, m in enumerate(machines) if m.can_deliver(p.capability)]
            for p in patients
        ]
        for p, el in zip(patients, self.eligible):
            if not el:
                raise ValueError(f"{p.patient_id}: no machine supports '{p.capability}'")

        # Beyond the horizon assume a normal, fully staffed week.
        tail_cap = np.array([[m.open_minutes] * self.tail for m in machines], dtype=float)
        self.base_free = np.hstack([self.cap.machine_minutes, tail_cap])
        self.base_starts = np.concatenate([self.cap.new_start_slots,
                                           np.full(self.tail, self.cap.new_start_slots.max()
                                                   if self.D else 4)])

    # ---------------------------------------------------------------- decoder
    def decode(self, order: Sequence[int]):
        free = self.base_free.copy()
        starts = self.base_starts.copy()
        total = free.shape[1]
        start = np.full(len(self.patients), -1)
        mach = np.full(len(self.patients), -1)

        for k in order:
            p = self.patients[k]
            F, slot, e = p.fractions, p.slot_minutes, int(self.earliest[k])
            best = None
            for m in self.eligible[k]:
                bad = (free[m] < slot).astype(np.int32)
                csum = np.concatenate(([0], np.cumsum(bad)))
                n_windows = total - F + 1
                if n_windows <= e:
                    continue
                window_bad = csum[F:F + n_windows] - csum[:n_windows]
                ok = (window_bad == 0) & (starts[:n_windows] > 0)
                ok[:e] = False
                idx = np.flatnonzero(ok)
                if idx.size == 0:
                    continue
                s = int(idx[0])
                slack = float(free[m, s:s + F].sum())
                cand = (s, -slack, m)
                if best is None or cand < best:
                    best = cand
            if best is None:
                continue
            s, _, m = best
            free[m, s:s + F] -= slot
            starts[s] -= 1
            start[k], mach[k] = s, m
        return start, mach, free

    def cost(self, start: np.ndarray, mach: np.ndarray, free: np.ndarray) -> float:
        cfg = self.cfg
        c = 0.0
        for k, p in enumerate(self.patients):
            w = PRIORITY_WEIGHT[p.priority]
            if start[k] < 0:
                c += cfg.unscheduled_penalty * w
                continue
            wait = start[k] - self.sim_day[k]
            c += w * wait
            over = wait - p.target_wait_days
            if over > 0:
                c += cfg.breach_penalty * w * over
        # keep machines evenly loaded inside the horizon
        cap = self.cap.machine_minutes
        used = cap - free[:, :self.D]
        with np.errstate(invalid="ignore", divide="ignore"):
            util = np.where(cap.sum(1) > 0, used.sum(1) / cap.sum(1), 0.0)
        c += cfg.balance_weight * 100.0 * float(np.std(util))
        return float(c)

    def _build(self, method, order, runtime, trace=None) -> Schedule:
        start, mach, free = self.decode(order)
        cost = self.cost(start, mach, free)
        assignments = []
        for k, p in enumerate(self.patients):
            s = int(start[k]) if start[k] >= 0 else None
            assignments.append(Assignment(
                patient=p,
                machine_id=self.machines[mach[k]].machine_id if s is not None else None,
                plan_ready_day=int(self.ready_day[k]),
                earliest_day=int(self.earliest[k]),
                start_day=s,
                end_day=None if s is None else s + p.fractions - 1,
                sim_day=int(self.sim_day[k]),
            ))
        used = self.cap.machine_minutes - free[:, :self.D]
        return Schedule(method, self.cap.calendar, self.machines, assignments,
                        self.cap.machine_minutes.copy(), used, cost, runtime, trace or [])

    # ---------------------------------------------------------------- methods
    def fcfs(self) -> Schedule:
        t = time.perf_counter()
        order = sorted(range(len(self.patients)),
                       key=lambda k: (self.patients[k].sim_date, self.patients[k].patient_id))
        return self._build("First come, first served", order, time.perf_counter() - t)

    def priority_greedy(self) -> Schedule:
        t = time.perf_counter()
        return self._build("Priority greedy", self._priority_order(), time.perf_counter() - t)

    def _priority_order(self) -> List[int]:
        # most urgent first, then the earliest-ready, then the longest course
        return sorted(range(len(self.patients)), key=lambda k: (
            PRIORITY_RANK[self.patients[k].priority], self.earliest[k],
            -self.patients[k].fractions, self.patients[k].patient_id))

    def anneal(self, iterations: int = 600, t0: float = 30.0, cooling: float = 0.993,
               seed: Optional[int] = None) -> Schedule:
        """Simulated annealing over patient orderings."""
        rng = random.Random(self.cfg.seed if seed is None else seed)
        tic = time.perf_counter()

        order = self._priority_order()
        cur_cost = self.cost(*self.decode(order))
        best_order, best_cost = list(order), cur_cost
        trace = [cur_cost]
        temp = t0
        n = len(order)

        for _ in range(iterations):
            cand = list(order)
            move = rng.random()
            if move < 0.45:                       # swap neighbours
                i = rng.randrange(n - 1)
                cand[i], cand[i + 1] = cand[i + 1], cand[i]
            elif move < 0.80:                     # swap any two
                i, j = rng.sample(range(n), 2)
                cand[i], cand[j] = cand[j], cand[i]
            else:                                 # move one patient earlier
                i = rng.randrange(1, n)
                j = rng.randrange(0, i)
                cand.insert(j, cand.pop(i))

            c = self.cost(*self.decode(cand))
            if c <= cur_cost or rng.random() < math.exp(-(c - cur_cost) / max(temp, 1e-9)):
                order, cur_cost = cand, c
                if c < best_cost:
                    best_order, best_cost = list(cand), c
            temp *= cooling
            trace.append(best_cost)

        return self._build("Optimized (simulated annealing)", best_order,
                           time.perf_counter() - tic, trace)


# --------------------------------------------------------------------------
# KPIs
# --------------------------------------------------------------------------
def kpis(schedule: Schedule) -> Dict[str, float]:
    a = schedule.assignments
    sched = [x for x in a if x.scheduled]
    waits = np.array([x.wait_days for x in sched], dtype=float) if sched else np.array([np.nan])
    cap = schedule.capacity.sum()
    out = {
        "patients": len(a),
        "scheduled": len(sched),
        "mean_wait_days": float(np.nanmean(waits)),
        "median_wait_days": float(np.nanmedian(waits)),
        "p90_wait_days": float(np.nanpercentile(waits, 90)),
        "target_breaches": sum(1 for x in a if x.breached),
        "machine_utilization_pct": float(100.0 * schedule.used.sum() / cap) if cap else 0.0,
        "cost": schedule.cost,
    }
    for pr in PRIORITY_RANK:
        w = [x.wait_days for x in sched if x.patient.priority == pr]
        out[f"mean_wait_{pr}"] = float(np.mean(w)) if w else float("nan")
    return out


def utilization_by_machine(schedule: Schedule) -> Dict[str, float]:
    out = {}
    for i, m in enumerate(schedule.machines):
        cap = schedule.capacity[i].sum()
        out[m.machine_id] = float(100.0 * schedule.used[i].sum() / cap) if cap else 0.0
    return out


def compare_kpis(schedules: List[Schedule]) -> str:
    keys = [("scheduled", "Patients scheduled", "{:.0f}"),
            ("mean_wait_days", "Mean wait (working days)", "{:.2f}"),
            ("median_wait_days", "Median wait", "{:.1f}"),
            ("p90_wait_days", "90th pct wait", "{:.1f}"),
            ("mean_wait_emergent", "Mean wait - emergent", "{:.2f}"),
            ("mean_wait_urgent", "Mean wait - urgent", "{:.2f}"),
            ("mean_wait_routine", "Mean wait - routine", "{:.2f}"),
            ("target_breaches", "Target-wait breaches", "{:.0f}"),
            ("machine_utilization_pct", "Linac utilization %", "{:.1f}"),
            ("cost", "Objective (lower=better)", "{:.0f}")]
    data = [kpis(s) for s in schedules]
    width = 30
    head = f"{'KPI':<{width}}" + "".join(f"{s.method[:24]:>26}" for s in schedules)
    lines = [head, "-" * len(head)]
    for k, label, fmt in keys:
        lines.append(f"{label:<{width}}" + "".join(f"{fmt.format(d[k]):>26}" for d in data))
    return "\n".join(lines)
