import unittest
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from oracle_rt.io import load_holidays, load_machines, load_patients, load_staff
from oracle_rt.scheduler import (Machine, Patient, ScheduleBuilder, SchedulerConfig, StaffMember,
                                 day_index, kpis, working_days)

DATA = Path(__file__).resolve().parents[1] / "data"
MON = date(2027, 1, 4)


def _staff(therapists=4, physicists=1, dosimetrists=2):
    s = []
    s += [StaffMember(f"T{i}", "therapist", {0, 1, 2, 3, 4}) for i in range(therapists)]
    s += [StaffMember(f"P{i}", "physicist", {0, 1, 2, 3, 4}) for i in range(physicists)]
    s += [StaffMember(f"D{i}", "dosimetrist", {0, 1, 2, 3, 4}) for i in range(dosimetrists)]
    return s


def _patient(pid, prio="routine", fx=5, cap="IMRT", sim=MON, slot=20, hours=4.0):
    return Patient(pid, "prostate", "IMRT7", cap, fx, prio, sim, slot, hours)


class TestCalendar(unittest.TestCase):
    def test_working_days_skip_weekends_and_holidays(self):
        days = working_days(MON, 10, {date(2027, 1, 6)})
        self.assertEqual(len(days), 10)
        self.assertTrue(all(d.weekday() < 5 for d in days))
        self.assertNotIn(date(2027, 1, 6), days)

    def test_day_index_before_horizon_is_negative(self):
        cal = working_days(MON, 5)
        self.assertEqual(day_index(cal, MON), 0)
        self.assertEqual(day_index(cal, MON - timedelta(days=3)), -1)   # previous Friday
        self.assertEqual(day_index(cal, date(2027, 1, 9)), 5)           # Saturday -> after horizon


class TestScheduler(unittest.TestCase):
    def test_never_overbooks_a_machine(self):
        machines = [Machine("L1", "A", {"IMRT", "3D"}, 60)]
        patients = [_patient(f"P{i}", fx=4, slot=20) for i in range(6)]
        cfg = SchedulerConfig(start_date=MON, horizon_days=20)
        sched = ScheduleBuilder(patients, machines, _staff(), cfg).priority_greedy()
        self.assertTrue((sched.used <= sched.capacity + 1e-9).all())
        self.assertEqual(kpis(sched)["scheduled"], 6)

    def test_fractions_are_consecutive_on_one_machine(self):
        machines = [Machine("L1", "A", {"IMRT"}, 120), Machine("L2", "B", {"IMRT"}, 120)]
        patients = [_patient(f"P{i}", fx=6) for i in range(5)]
        cfg = SchedulerConfig(start_date=MON, horizon_days=25)
        sched = ScheduleBuilder(patients, machines, _staff(), cfg).priority_greedy()
        for a in sched.assignments:
            self.assertEqual(a.end_day - a.start_day + 1, a.patient.fractions)
            self.assertIn(a.machine_id, {"L1", "L2"})

    def test_capability_is_respected(self):
        machines = [Machine("L1", "A", {"3D"}, 300), Machine("SRS", "B", {"SRS"}, 300)]
        patients = [_patient("P1", cap="SRS", fx=1), _patient("P2", cap="3D", fx=3)]
        cfg = SchedulerConfig(start_date=MON, horizon_days=10)
        sched = ScheduleBuilder(patients, machines, _staff(), cfg).priority_greedy()
        by_id = {a.patient.patient_id: a for a in sched.assignments}
        self.assertEqual(by_id["P1"].machine_id, "SRS")
        self.assertEqual(by_id["P2"].machine_id, "L1")

    def test_missing_capability_raises(self):
        with self.assertRaises(ValueError):
            ScheduleBuilder([_patient("P1", cap="PROTON")], [Machine("L1", "A", {"3D"}, 300)],
                            _staff(), SchedulerConfig(start_date=MON))

    def test_emergent_goes_first(self):
        machines = [Machine("L1", "A", {"IMRT"}, 40)]
        patients = [_patient("R1", fx=3), _patient("E1", prio="emergent", fx=3)]
        cfg = SchedulerConfig(start_date=MON, horizon_days=15)
        sched = ScheduleBuilder(patients, machines, _staff(), cfg).priority_greedy()
        a = {x.patient.patient_id: x for x in sched.assignments}
        self.assertLess(a["E1"].start_day, a["R1"].start_day)
        self.assertEqual(a["E1"].start_day, 0)

    def test_no_therapists_no_treatment(self):
        machines = [Machine("L1", "A", {"IMRT"}, 300)]
        cfg = SchedulerConfig(start_date=MON, horizon_days=5)
        b = ScheduleBuilder([_patient("P1", fx=1)], machines, _staff(therapists=1), cfg)
        self.assertEqual(b.cap.machine_minutes.sum(), 0)

    def test_annealing_not_worse_than_greedy(self):
        patients = load_patients(DATA / "patients.csv")
        cfg = SchedulerConfig(start_date=MON, horizon_days=60,
                              holidays=load_holidays(DATA / "holidays.csv"))
        b = ScheduleBuilder(patients, load_machines(DATA / "machines.csv"),
                            load_staff(DATA / "staff.csv"), cfg)
        greedy = b.priority_greedy()
        sa = b.anneal(iterations=120)
        self.assertLessEqual(sa.cost, greedy.cost + 1e-9)
        self.assertTrue(np.all(sa.used <= sa.capacity + 1e-9))


if __name__ == "__main__":
    unittest.main()
