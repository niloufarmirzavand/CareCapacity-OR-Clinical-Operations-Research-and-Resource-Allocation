"""
Command-line entry point.

    python -m CareCapacity-OR-Clinical-Operations-Research-and-Resource-Allocation sites
    python -m CareCapacity-OR-Clinical-Operations-Research-and-Resource-Allocation plan     --site head_neck --technique IMRT7
    python -m CareCapacity-OR-Clinical-Operations-Research-and-Resource-Allocation compare  --site lung
    python -m CareCapacity-OR-Clinical-Operations-Research-and-Resource-Allocation schedule --data data --iterations 800
    python -m CareCapacity-OR-Clinical-Operations-Research-and-Resource-Allocation demo     --out outputs
"""

from __future__ import annotations

import argparse
import sys
from datetime import date, datetime
from pathlib import Path
from typing import List

from . import __version__
from . import plots
from .dose import DoseInfluenceMatrix
from .evaluation import conformity_indices, evaluate_goals, format_goal_table, plan_summary
from .io import (load_holidays, load_machines, load_patients, load_staff, write_rows,
                 write_schedule)
from .optimizer import optimize_plan
from .phantom import available_sites, build_phantom
from .protocols import protocol_for
from .scheduler import (ScheduleBuilder, SchedulerConfig, compare_kpis, kpis,
                        utilization_by_machine)
from .techniques import CATALOG, compare_techniques, ranking_table



def _rule(title: str = ""):
    print(f"\n── {title} " + "─" * max(0, 70 - len(title)))


# --------------------------------------------------------------------------
# sub-commands
# --------------------------------------------------------------------------
def cmd_sites(_args) -> int:
    for s in available_sites():
        print(build_phantom(s).describe(), end="\n\n")
    return 0


def cmd_plan(args) -> int:
    out = Path(args.out)
    ph = build_phantom(args.site)
    protocol = protocol_for(ph.site, ph.prescription_gy)
    tech = CATALOG[args.technique.upper()]
    _rule(f"Planning {ph.site} with {tech.label}")
    dij = DoseInfluenceMatrix(ph, tech.beams())
    print(f"dose-influence matrix: {dij.n_voxels} voxels x {dij.n_beamlets} beamlets")
    plan = optimize_plan(dij, protocol, technique=tech.key, open_fields=not tech.modulated)
    checks = evaluate_goals(ph, plan.dose_grid, protocol)
    print(format_goal_table(checks))
    ci = conformity_indices(ph, plan.dose_grid)
    print(f"\nPaddick CI {ci['Paddick_CI']:.3f} | RTOG CI {ci['RTOG_CI']:.3f} | HI {ci['HI']:.3f}"
          f" | {len(plan.history)} iterations in {plan.runtime_s:.2f} s")
    for n in plan.notes:
        print("  note:", n)

    stem = f"{ph.site}_{tech.key}"
    plots.dose_wash(plan, out / f"{stem}_dose.png")
    plots.dvh_plot([plan], out / f"{stem}_dvh.png")
    plots.convergence_plot(plan, out / f"{stem}_convergence.png")
    summary = plan_summary(ph, plan.dose_grid)
    write_rows(out / f"{stem}_metrics.csv", ["structure", "Dmean", "Dmax", "D2", "D50", "D95", "D98"],
               ([k] + [f"{v[m]:.2f}" for m in ("Dmean", "Dmax", "D2", "D50", "D95", "D98")]
                for k, v in summary.items()))
    print(f"\nfigures and metrics written to {out}/")
    return 0


def cmd_compare(args) -> int:
    out = Path(args.out)
    ph = build_phantom(args.site)
    protocol = protocol_for(ph.site, ph.prescription_gy)
    keys = [k.strip().upper() for k in args.techniques.split(",")] if args.techniques else None
    _rule(f"Comparing techniques for {ph.site}")
    results = compare_techniques(ph, protocol, keys)
    print(ranking_table(results))
    best = results[0]
    print(f"\nRecommendation: {best.technique.label}  "
          f"(score {best.score:.1f}, {best.n_pass}/{len(best.checks)} goals met, "
          f"{best.technique.slot_minutes} min/fraction)")
    _rule("Clinical goals - recommended plan")
    print(format_goal_table(best.checks))

    plots.technique_scores(results, out / f"{ph.site}_technique_scores.png")
    plots.dvh_plot([r.plan for r in results[:3]], out / f"{ph.site}_dvh_comparison.png",
                   labels=[r.technique.key for r in results[:3]])
    for r in results:
        plots.dose_wash(r.plan, out / f"{ph.site}_{r.technique.key}_dose.png",
                        title=f"{ph.site} · {r.technique.label}")
    write_rows(out / f"{ph.site}_technique_ranking.csv",
               ["rank", "technique", "score", "goals_met", "goals_total", "must_meet_failures",
                "coverage_v95", "HI", "paddick_ci", "integral_dose", "slot_minutes"],
               ([i, r.technique.key, f"{r.score:.2f}", r.n_pass, len(r.checks), r.n_must_fail,
                 f"{r.indices['Coverage_V95']:.1f}", f"{r.indices['HI']:.3f}",
                 f"{r.indices['Paddick_CI']:.3f}", f"{r.indices['IntegralDose']:.2f}",
                 r.technique.slot_minutes] for i, r in enumerate(results, 1)))
    print(f"\nfigures and ranking written to {out}/")
    return 0


def _load_department(data_dir: Path):
    patients = load_patients(data_dir / "patients.csv")
    machines = load_machines(data_dir / "machines.csv")
    staff = load_staff(data_dir / "staff.csv")
    holidays = load_holidays(data_dir / "holidays.csv")
    return patients, machines, staff, holidays


def cmd_schedule(args) -> int:
    out = Path(args.out)
    data_dir = Path(args.data)
    patients, machines, staff, holidays = _load_department(data_dir)
    cfg = SchedulerConfig(start_date=datetime.strptime(args.start, "%Y-%m-%d").date(),
                          horizon_days=args.horizon, holidays=holidays, seed=args.seed)
    _rule(f"Scheduling {len(patients)} patients on {len(machines)} linacs, "
          f"{len(staff)} staff, {args.horizon} working days")
    builder = ScheduleBuilder(patients, machines, staff, cfg)
    for n in builder.cap.notes[:8]:
        print("  roster:", n)

    schedules = [builder.fcfs(), builder.priority_greedy(),
                 builder.anneal(iterations=args.iterations)]
    print()
    print(compare_kpis(schedules))
    best = schedules[-1]
    _rule("Linac load (optimized)")
    for m, u in utilization_by_machine(best).items():
        bar = "█" * int(u / 2.5)
        print(f"  {m:<9} {u:5.1f}%  {bar}")

    write_schedule(best, out / "schedule_optimized.csv")
    write_schedule(schedules[0], out / "schedule_fcfs.csv")
    plots.gantt(best, out / "schedule_gantt.png")
    plots.utilization_heatmap(best, out / "linac_utilization.png")
    plots.wait_comparison(schedules, out / "wait_by_priority.png")
    plots.annealing_trace(best, out / "annealing_trace.png")
    k = [kpis(s) for s in schedules]
    write_rows(out / "schedule_kpis.csv", ["kpi"] + [s.method for s in schedules],
               ([key] + [f"{d[key]:.3f}" if isinstance(d[key], float) else d[key] for d in k]
                for key in k[0]))
    print(f"\nschedule, KPIs and figures written to {out}/")
    return 0


def cmd_demo(args) -> int:
    out = Path(args.out)
    print(BANNER.format(v=__version__))
    for site in ("head_neck", "lung", "prostate"):
        cmd_compare(argparse.Namespace(site=site, techniques=None, out=str(out / "planning")))
    cmd_schedule(argparse.Namespace(data=args.data, start=args.start, horizon=args.horizon,
                                    iterations=args.iterations, seed=7,
                                    out=str(out / "scheduling")))
    _rule("Done")
    print(f"Everything is in {out.resolve()}")
    return 0


# --------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="oracle_rt",
                                description="Radiotherapy plan selection and department scheduling.")
    p.add_argument("--version", action="version", version=f"oracle_rt {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("sites", help="describe the built-in phantoms").set_defaults(func=cmd_sites)

    sp = sub.add_parser("plan", help="optimize one plan")
    sp.add_argument("--site", default="prostate", choices=available_sites())
    sp.add_argument("--technique", default="IMRT7", choices=sorted(CATALOG))
    sp.add_argument("--out", default="outputs/plan")
    sp.set_defaults(func=cmd_plan)

    sp = sub.add_parser("compare", help="rank delivery techniques for a site")
    sp.add_argument("--site", default="head_neck", choices=available_sites())
    sp.add_argument("--techniques", default=None, help="comma list, e.g. 3DCRT,IMRT7,VMAT")
    sp.add_argument("--out", default="outputs/compare")
    sp.set_defaults(func=cmd_compare)

    def sched_args(sp):
        sp.add_argument("--data", default="data")
        sp.add_argument("--start", default="2027-01-04")
        sp.add_argument("--horizon", type=int, default=60)
        sp.add_argument("--iterations", type=int, default=800)

    sp = sub.add_parser("schedule", help="build a department schedule")
    sched_args(sp)
    sp.add_argument("--seed", type=int, default=7)
    sp.add_argument("--out", default="outputs/schedule")
    sp.set_defaults(func=cmd_schedule)

    sp = sub.add_parser("demo", help="run the full showcase end to end")
    sched_args(sp)
    sp.add_argument("--out", default="outputs")
    sp.set_defaults(func=cmd_demo)
    return p


def main(argv: List[str] = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
