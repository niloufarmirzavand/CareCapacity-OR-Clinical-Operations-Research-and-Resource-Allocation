"""Matplotlib figures: dose wash, DVHs, technique comparison, Gantt and heatmaps."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import matplotlib

matplotlib.use("Agg")  # headless - we only ever write files
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch

from .evaluation import dvh_table
from .optimizer import PlanResult
from .scheduler import PRIORITY_RANK, Schedule, utilization_by_machine
from .techniques import TechniqueResult

PALETTE = {
    "ink": "#1d2433",
    "muted": "#6b7385",
    "grid": "#e6e8ee",
    "accent": "#0f6fff",
    "warn": "#e8590c",
    "good": "#2b8a3e",
}
PRIORITY_COLORS = {"emergent": "#c92a2a", "urgent": "#f08c00", "routine": "#1971c2"}

DOSE_CMAP = LinearSegmentedColormap.from_list(
    "oracle_rt_dose",
    ["#00000000", "#2c3e94", "#1c9cd8", "#38c172", "#f6d33c", "#f2711c", "#d7263d"],
)


def _style(ax, title: Optional[str] = None):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(PALETTE["muted"])
    ax.tick_params(colors=PALETTE["muted"], labelsize=8)
    ax.grid(True, color=PALETTE["grid"], linewidth=0.8)
    ax.set_axisbelow(True)
    if title:
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold", color=PALETTE["ink"])


def _save(fig, path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


# --------------------------------------------------------------------------
# Planning figures
# --------------------------------------------------------------------------
def dose_wash(plan: PlanResult, path, title: Optional[str] = None) -> Path:
    ph = plan.phantom
    rx = ph.prescription_gy
    fig, ax = plt.subplots(figsize=(5.4, 5.0))
    rho = ph.density_map()
    ax.imshow(rho, cmap="gray", vmin=0, vmax=1.8, interpolation="nearest")
    masked = np.ma.masked_less(plan.dose_grid, 0.1 * rx)
    im = ax.imshow(masked, cmap=DOSE_CMAP, vmin=0, vmax=1.1 * rx, alpha=0.75,
                   interpolation="bilinear")
    for s in ph.structures.values():
        if s.kind == "body":
            continue
        ax.contour(s.mask.astype(float), levels=[0.5], colors=[s.color],
                   linewidths=1.6 if s.kind == "target" else 1.0)
    # beam directions as small arrows around the slice
    r0, c0 = ph.isocenter
    for b in plan.beams:
        th = np.deg2rad(b.angle_deg)
        sx, sy = np.sin(th), -np.cos(th)
        ax.annotate("", xy=(c0 + 18 * sx, r0 + 18 * sy), xytext=(c0 + 31 * sx, r0 + 31 * sy),
                    arrowprops=dict(arrowstyle="->", color="#ffffffaa", lw=0.8))
    ax.set_xticks([]), ax.set_yticks([])
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label("Dose (Gy)", fontsize=8)
    handles = [Patch(color=s.color, label=s.name) for s in ph.structures.values() if s.kind != "body"]
    ax.legend(handles=handles, loc="lower center", ncol=3, fontsize=7, frameon=False,
              bbox_to_anchor=(0.5, -0.17))
    ax.set_title(title or f"{ph.site} - {plan.technique}", loc="left", fontsize=11,
                 fontweight="bold", color=PALETTE["ink"])
    return _save(fig, path)


def dvh_plot(plans: List[PlanResult], path, labels: Optional[List[str]] = None) -> Path:
    """Overlay DVHs of several plans (solid, dashed, dotted ...)."""
    styles = ["-", "--", ":", "-."]
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    ph = plans[0].phantom
    for k, plan in enumerate(plans):
        table = dvh_table(plan.phantom, plan.dose_grid)
        for name, (bins, vol) in table.items():
            color = plan.phantom.structures[name].color
            ax.plot(bins, vol, styles[k % len(styles)], color=color, lw=1.6,
                    label=name if k == 0 else None)
    ax.axvline(ph.prescription_gy, color=PALETTE["muted"], lw=0.8, ls=":")
    ax.set_xlabel("Dose (Gy)"), ax.set_ylabel("Volume (%)")
    ax.set_ylim(0, 102)
    _style(ax, "Cumulative dose-volume histograms")
    leg = ax.legend(fontsize=7, frameon=False, ncol=2, loc="upper right")
    if labels and len(plans) > 1:
        from matplotlib.lines import Line2D
        extra = [Line2D([0], [0], color=PALETTE["ink"], ls=styles[i % len(styles)], label=l)
                 for i, l in enumerate(labels)]
        ax.add_artist(leg)
        ax.legend(handles=extra, fontsize=7, frameon=False, loc="lower left")
    return _save(fig, path)


def convergence_plot(plan: PlanResult, path) -> Path:
    fig, ax = plt.subplots(figsize=(6, 3.2))
    h = np.asarray(plan.history)
    ax.semilogy(np.arange(len(h)), h, color=PALETTE["accent"], lw=1.6)
    ax.set_xlabel("Iteration"), ax.set_ylabel("Objective")
    _style(ax, f"Optimizer convergence ({len(h)} iterations, {plan.runtime_s:.2f} s)")
    return _save(fig, path)


def technique_scores(results: List[TechniqueResult], path) -> Path:
    comps = ["goals", "coverage", "homogeneity", "conformity", "normal_tissue",
             "delivery_time", "complexity"]
    colors = ["#1c7ed6", "#4dabf7", "#74c0fc", "#a5d8ff", "#69db7c", "#ffa94d", "#ffd43b"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"width_ratios": [1.1, 1]})

    ax = axes[0]
    names = [r.technique.key for r in results]
    ax.barh(names[::-1], [r.score for r in results][::-1],
            color=[PALETTE["good"] if i == len(results) - 1 else "#adb5bd"
                   for i in range(len(results))])
    for i, r in enumerate(results[::-1]):
        ax.text(r.score + 1, i, f"{r.score:.1f}", va="center", fontsize=8, color=PALETTE["ink"])
    ax.set_xlim(0, 105)
    ax.set_xlabel("Composite score (0-100)")
    _style(ax, "Technique ranking")

    ax = axes[1]
    x = np.arange(len(comps))
    width = 0.8 / len(results)
    for i, r in enumerate(results):
        ax.bar(x + i * width, [r.components[c] for c in comps], width, label=r.technique.key,
               color=colors[i % len(colors)], edgecolor="white")
    ax.set_xticks(x + width * (len(results) - 1) / 2)
    ax.set_xticklabels([c.replace("_", "\n") for c in comps], fontsize=7)
    ax.set_ylim(0, 1.1)
    ax.legend(fontsize=7, frameon=False, ncol=len(results))
    _style(ax, "Score components (1 = best)")
    fig.tight_layout()
    return _save(fig, path)


# --------------------------------------------------------------------------
# Scheduling figures
# --------------------------------------------------------------------------
def gantt(schedule: Schedule, path, max_rows: int = 60) -> Path:
    rows = sorted([a for a in schedule.assignments if a.scheduled],
                  key=lambda a: (a.start_day, PRIORITY_RANK[a.patient.priority]))[:max_rows]
    fig_h = max(4, 0.16 * len(rows) + 1.2)
    fig, ax = plt.subplots(figsize=(11, fig_h))
    machine_idx = {m.machine_id: i for i, m in enumerate(schedule.machines)}
    hatches = ["", "///", "...", "xx", "\\\\"]
    for y, a in enumerate(rows):
        color = PRIORITY_COLORS[a.patient.priority]
        # waiting period (sim -> first fraction) as a thin grey line
        ax.plot([max(a.sim_day, -5), a.start_day], [y, y], color="#ced4da", lw=1.2)
        ax.barh(y, a.end_day - a.start_day + 1, left=a.start_day, height=0.7, color=color,
                alpha=0.85, hatch=hatches[machine_idx[a.machine_id] % len(hatches)],
                edgecolor="white", linewidth=0.3)
        ax.text(a.end_day + 1.3, y, f"{a.patient.patient_id} · {a.machine_id}",
                va="center", fontsize=6, color=PALETTE["muted"])
    ax.set_yticks([])
    ax.invert_yaxis()
    D = len(schedule.calendar)
    ticks = list(range(0, D, 5))
    ax.set_xticks(ticks)
    ax.set_xticklabels([schedule.calendar[t].strftime("%b %d") for t in ticks], fontsize=7)
    ax.axvline(0, color=PALETTE["ink"], lw=0.8)
    ax.set_xlim(-5, D + 12)
    handles = [Patch(color=c, label=p) for p, c in PRIORITY_COLORS.items()]
    handles += [Patch(facecolor="white", edgecolor=PALETTE["muted"], hatch=hatches[i], label=m.machine_id)
                for i, m in enumerate(schedule.machines)]
    ax.legend(handles=handles, fontsize=7, ncol=len(handles), frameon=False,
              loc="upper center", bbox_to_anchor=(0.5, -0.04))
    _style(ax, f"Treatment courses - {schedule.method}")
    return _save(fig, path)


def utilization_heatmap(schedule: Schedule, path) -> Path:
    cap = schedule.capacity
    with np.errstate(divide="ignore", invalid="ignore"):
        util = np.where(cap > 0, schedule.used / cap, np.nan)
    fig, ax = plt.subplots(figsize=(11, 2.4))
    cmap = plt.get_cmap("YlGnBu").copy()
    cmap.set_bad("#f1f3f5")
    im = ax.imshow(util * 100, aspect="auto", cmap=cmap, vmin=0, vmax=100, interpolation="nearest")
    ax.set_yticks(range(len(schedule.machines)))
    ax.set_yticklabels([m.machine_id for m in schedule.machines], fontsize=8)
    ticks = list(range(0, len(schedule.calendar), 5))
    ax.set_xticks(ticks)
    ax.set_xticklabels([schedule.calendar[t].strftime("%b %d") for t in ticks], fontsize=7)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
    cb.set_label("% of free minutes booked", fontsize=7)
    ax.set_title("Linac booking of available minutes (grey = closed / unstaffed)", loc="left",
                 fontsize=10, fontweight="bold", color=PALETTE["ink"])
    return _save(fig, path)


def wait_comparison(schedules: List[Schedule], path) -> Path:
    fig, ax = plt.subplots(figsize=(8, 3.8))
    pr = list(PRIORITY_RANK)
    width = 0.8 / len(schedules)
    shades = ["#adb5bd", "#74c0fc", "#1c7ed6", "#0b3d91"]
    for i, s in enumerate(schedules):
        vals = []
        for p in pr:
            w = [a.wait_days for a in s.assignments if a.scheduled and a.patient.priority == p]
            vals.append(np.mean(w) if w else 0)
        bars = ax.bar(np.arange(len(pr)) + i * width, vals, width, label=s.method,
                      color=shades[i % len(shades)])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.15, f"{v:.1f}", ha="center", fontsize=7)
    ax.set_xticks(np.arange(len(pr)) + width * (len(schedules) - 1) / 2)
    ax.set_xticklabels([p.title() for p in pr])
    ax.set_ylabel("Mean wait (working days)")
    ax.legend(fontsize=7, frameon=False)
    _style(ax, "Simulation-to-treatment wait by priority")
    return _save(fig, path)


def annealing_trace(schedule: Schedule, path) -> Path:
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.plot(schedule.cost_trace, color=PALETTE["accent"], lw=1.5)
    ax.set_xlabel("Iteration"), ax.set_ylabel("Best cost so far")
    _style(ax, "Simulated annealing progress")
    return _save(fig, path)


def machine_bars(schedule: Schedule, path) -> Path:
    util = utilization_by_machine(schedule)
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.bar(list(util), list(util.values()), color=PALETTE["accent"])
    for i, v in enumerate(util.values()):
        ax.text(i, v + 1, f"{v:.0f}%", ha="center", fontsize=8)
    ax.set_ylim(0, 100)
    ax.set_ylabel("% of free minutes used")
    _style(ax, "New-start load by linac")
    return _save(fig, path)
