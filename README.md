<div align="center">

#  CareCapacity-OR-Clinical-Operations-Research-and-Resource-Allocation (CC-CORRA)

### Analytical optimization for radiation oncology: choosing the plan, then finding the machine time for it

![python](https://img.shields.io/badge/python-3.9%2B-3776AB?logo=python&logoColor=white)
![numpy](https://img.shields.io/badge/built%20on-NumPy%20%2F%20SciPy-013243?logo=numpy)
![data](https://img.shields.io/badge/data-100%25%20synthetic-8250df)
![status](https://img.shields.io/badge/status-research%20prototype-f08c00)

<img src="docs/images/head_neck_VMAT_dose.png" width="46%"/> <img src="docs/images/head_neck_3DCRT_dose.png" width="46%"/>

<sub>Same head & neck case, two techniques. Left: VMAT bends the high-dose region away from both parotids. Right: a 4-field 3D-conformal box can't, and both parotids end up near 39 Gy mean against a 26 Gy goal.</sub>

</div>

---

## Why this exists

A radiation oncology department has to answer two questions for every new patient:

1. **Which treatment technique gives this patient the best plan?** For example 3D-conformal, IMRT or VMAT, judged on tumour coverage against dose to the organs nearby.
2. **When and where can we actually deliver it?** That depends on linacs, vaults, therapists, physicists and dosimetrists. All of them are limited and all of them get sick, go on leave or go down for maintenance.

Most tools answer one question and ignore the other. CC-CORRA answers both in one pipeline. The technique it recommends sets the number of machine-minutes per fraction and the dosimetry hours. Those numbers go straight into a scheduler that respects staffing and equipment limits and puts the most urgent patients first.

The aims are **safer care**: no overbooked machines and no forgotten breaches of the start-time target. They are also **better plans**, since the technique is picked on evidence rather than habit, and **better use of costly equipment**.

> **Research prototype.** The phantoms, protocols and departments in this repository are synthetic.Users should replace the sample data with their own institutional data.  Nothing here is a clinical system or a substitute for a licensed treatment planning system.

---

## What's inside

| Module | What it does | Methods |
|---|---|---|
| `phantom.py` | Builds synthetic axial slices for **prostate**, **head & neck** and **lung** with targets, OARs and tissue densities | analytic geometry, binary morphology |
| `dose.py` | Pencil-beam **dose-influence matrix** `D = A·x` | radiological depth ray tracing, build-up + attenuation, inverse square, erf penumbra |
| `optimizer.py` | **Inverse planning** (fluence-map optimization) | FISTA accelerated projected gradient, backtracking, adaptive restart, DVH objectives, automatic re-weighting |
| `evaluation.py` | DVHs, `D95 / D2 / Dmean / Vx`, Paddick & RTOG conformity, homogeneity, gradient index, clinical-goal checks | |
| `techniques.py` | Plans every candidate technique and **ranks** them | multi-criteria scoring with hard must-meet constraints |
| `scheduler.py` | **Department scheduling** of linacs, rooms and staff | capacity modelling, priority dosimetry queue, sliding-window feasibility decoder, **simulated annealing** |
| `plots.py` | Dose wash, DVH overlays, score breakdowns, Gantt charts, utilization heatmaps | matplotlib |
| `cli.py` | `python -m oracle_rt ...` | argparse |


---

##  How the pieces fit

```mermaid
flowchart LR
    subgraph Planning
      A[Phantom + contours] --> B[Dose engine<br/>A = dose-influence matrix]
      B --> C{For each technique<br/>3DCRT · IMRT5 · IMRT7 · VMAT}
      C --> D[FISTA fluence optimization<br/>+ goal-driven re-weighting]
      D --> E[DVH, CI, HI,<br/>clinical goal checks]
      E --> F[Multi-criteria score<br/>& recommendation]
    end
    subgraph Operations
      G[(patients.csv)] --> H
      I[(machines.csv)] --> H
      J[(staff.csv)] --> H[Capacity model<br/>staffed linac minutes,<br/>physics checks, dosimetry hours]
      H --> K[Dosimetry queue<br/>→ earliest start]
      K --> L[Decoder + simulated annealing]
      L --> M[Schedule, KPIs, Gantt]
    end
    F -- slot minutes &<br/>planning hours --> G
```

---



Read more in **[docs/METHODOLOGY.md](docs/METHODOLOGY.md)**.

---

## ️ Project layout

```
CareCapacity-OR-clinical-operations-research-and-resource-allocation/
├── CareCapacity-OR-clinical-operations-research-and-resource-allocation/
│   ├── phantom.py        # synthetic anatomy
│   ├── dose.py           # pencil-beam dose-influence matrix
│   ├── protocols.py      # clinical goals + optimization objectives per site
│   ├── optimizer.py      # FISTA fluence-map optimization
│   ├── evaluation.py     # DVH, conformity, goal checks
│   ├── techniques.py     # technique catalog, scoring, recommendation
│   ├── scheduler.py      # capacity model, dosimetry queue, decoder, annealing
│   ├── io.py             # CSV in/out
│   ├── plots.py          # all figures
│   └── cli.py            # command-line interface
├── data/                 # synthetic department (patients, machines, staff, holidays)
├── scripts/make_sample_data.py
├── tests/                # 21 unit tests (gradients checked by finite differences)
└── docs/
```

##  Sample data

| file | rows | columns |
|---|---|---|
| `data/patients.csv` | 90 | `patient_id, site, technique, capability, fractions, priority, sim_date, slot_minutes, planning_hours, target_wait_days` |
| `data/machines.csv` | 4 | `machine_id, room, capabilities, open_minutes, maintenance_dates, booked_start_pct, booked_end_pct` |
| `data/staff.csv` | 16 | `staff_id, role, weekdays, hours_per_day, leave_dates` |
| `data/holidays.csv` | 2 | `date, name` |

All of it is generated by `scripts/make_sample_data.py` from a fixed seed. **No real patient data. Users should replace the sample data with their own institutional data.**

## ️ Roadmap

- [ ] 3-D phantoms and DICOM-RT import (RTSTRUCT / RTDOSE)
- [ ] Multi-criteria Pareto navigation instead of a single weighted score
- [ ] Robust optimization against setup error
- [ ] Stochastic arrivals plus rolling-horizon re-optimization for daily scheduling
- [ ] MIP formulation as an exact benchmark for the annealing heuristic


