# ORacle-RT: methodology notes

These notes explain the modelling choices behind the code. They cover what was simplified, why, and what would change in a clinical-grade version.

---

## 1. Anatomy and the dose model

### Phantoms
Each disease site is a single 64 × 64 axial slice with 4 mm voxels, so the slice is about 25.6 cm across. Structures are built from ellipses and circles and painted in order, so a tumour drawn inside the lung overrides the lung density. Relative electron densities are 1.0 for soft tissue, 0.25 for lung, 1.4–1.6 for bone and close to 0 for the airway.

### Dose-influence matrix
For beam `b` at gantry angle θ, the travel direction is `u = (−sin θ, cos θ)` and the lateral beam's-eye-view axis is `v = (cos θ, sin θ)`. For each voxel `p` and beamlet `j` with lateral centre `s_j`:

```
A[p, j] = PDD(z_rad) · ISQ(t) · L(s − s_j ; σ(z_rad))

PDD(z)  = (1 − e^{−z/z_b}) · e^{−μ z}          build-up + attenuation
ISQ(t)  = (SAD / (SAD + t))²                    inverse square
L(Δ;σ)  = ½ [erf((Δ + w/2)/(√2σ)) − erf((Δ − w/2)/(√2σ))]   beamlet of width w
σ(z)    = σ0 + k·z                              penumbra widens with depth
```

`z_rad` is the **radiological depth**: the density summed along the ray from the voxel back to the skin. It is traced with 2 mm steps. This is why lung tumours receive dose from beams that cross a lot of lung.

Beamlets are only created where they "see" the target plus an 8 mm margin, which mimics MLC collimation. The matrix is then scaled so that a uniform unit fluence gives a mean target dose of about 1.

**What a clinical system adds:** 3-D convolution/superposition or Monte Carlo dose, heterogeneity-corrected scatter, MLC leaf-sequencing constraints and machine-specific beam data.

---

## 2. Inverse planning

### Objective terms
| Term | Value | Gradient wrt dose |
|---|---|---|
| MinDose(D) | `w · mean((D − d)₊²)` | `−2w (D − d)₊ / n` |
| MaxDose(D) | `w · mean((d − D)₊²)` | `2w (d − D)₊ / n` |
| MeanDose(D) | `w · (mean d − D)₊²` | `2w (mean d − D)₊ / n` |
| DVHMax(D, V) | `w · Σ_{i ∈ S} (d_i − D)² / n` | `2w (d_i − D) / n` on `S` |

For the DVH term, `S` holds the voxels whose dose lies between `D` and `D_V`, the dose at the allowed volume. Voxels inside the allowed hot fraction are left out. The term is non-convex but has a well-defined subgradient almost everywhere, which is the standard approach in the field.

A **normal-tissue ring** (body minus the target dilated by 8 mm) carries a MaxDose term at 65 % of the prescription so dose doesn't spill sideways. A **smoothness penalty** `λ Σ (x_{j+1} − x_j)²` inside each beam keeps fluence maps deliverable. VMAT uses a larger λ because a moving gantry can't modulate as sharply.

Every gradient is checked against finite differences in `tests/test_planning.py`.

### Solver: FISTA with backtracking and restart
```
y ← x ← x0, t ← 1, L ← 1
repeat
    repeat  x⁺ = Π₊(y − ∇f(y)/L);  if sufficient decrease → break;  L ← 2L
    t⁺ = (1 + √(1 + 4t²)) / 2
    y  = x⁺ + ((t − 1)/t⁺)(x⁺ − x)
    if f(x⁺) > f(x): restart momentum (y ← x⁺, t⁺ ← 1)
    L ← 0.9 L
until relative change < tol
```
The projection `Π₊` onto `x ≥ 0` is a simple clip, so each iteration costs two matrix-vector products.

### Goal-driven re-weighting
Clinical goals and optimizer objectives are not the same thing. After each solve the plan is checked against the priority-1 goals. The weights of any structure that still fails are multiplied by 1.8 and the solver is warm-started, for up to two extra rounds. In the lung demo this is the step that brings `Lungs V20` under 30 %.

### 3D-conformal plans
For the forward-planned technique the beamlets of each beam are summed into one open-field column (`DoseInfluenceMatrix.beam_aggregated`). Only the four beam weights are optimized, which matches how a dosimetrist sets up a box technique.

---

## 3. Choosing the technique

Every candidate technique is planned with the same protocol. Its score is a weighted sum of components, each scaled to 0–1:

| Component | Definition | Weight |
|---|---|---:|
| Goal compliance | priority-weighted share of goals met (3 : 2 : 1), partial credit for misses under 5 % | 60 |
| Coverage | `V95 / 98 %`, capped at 1 | 15 |
| Conformity | Paddick CI | 10 |
| Homogeneity | `1 − HI / 0.25` | 8 |
| Normal tissue | best integral dose ÷ this plan's integral dose | 7 |
| Delivery time | best slot minutes ÷ this plan's slot minutes | 6 |
| Complexity | `1 / (1 + 2 · modulation index)` | 4 |

**Hard rule:** if any candidate meets every priority-1 goal, a candidate that fails one can never be ranked above it, however high its weighted score. The weights are kept in `ScoreWeights` so a department can tune them to its own priorities.

---

## 4. Scheduling

### Capacity model
For each working day:
* **Linacs staffed** = ⌊therapists on duty ÷ 2⌋. When there aren't enough therapists, the most versatile machines stay open first.
* **Free minutes** per linac = open minutes × (1 − existing booked share). The booked share falls linearly over the horizon as current patients finish. Machines in maintenance have zero minutes that day.
* **Physics checks** = physicists on duty × 3 new plans.
* **Dosimetry hours** = dosimetrist hours × 0.75 productive share.

### Dosimetry queue
Patients enter the dosimetry queue on their simulation day. Every day the available hours go to the queue in order of priority and then simulation date. A plan is *ready* on the day its hours are used up, and the earliest start is the following working day, after the physics check. Emergent cases such as cord compression or bleeding get a same-day clinical setup.

### Decoder
For a given order of patients, the decoder places each one at the earliest feasible `(start day, machine)` with:
* the machine able to deliver the technique,
* `slot_minutes` free on all `F` consecutive working days,
* a physics new-start slot free on the start day.

Ties go to the machine with the most slack, which spreads load. The window test is vectorised with cumulative sums, so one full decode of 90 patients takes about 4 ms.

### Search
Simulated annealing over permutations uses three moves: adjacent swap (45 %), random swap (35 %) and insertion (20 %). It starts at T₀ = 30 with geometric cooling of 0.993 and keeps track of the best solution found. The starting order is priority-greedy, so the result is never worse than that baseline.

### Cost
```
Σ_p  w_p · wait_p                      w = 40 (emergent), 8 (urgent), 1 (routine)
+ Σ_p  25 · w_p · max(0, wait_p − target_p)
+ 5000 · w_p   for each unscheduled patient
+ 200 · std(utilization across linacs)
```

### Limitations and next steps
* The patient list is known up front. A rolling-horizon version would re-optimize every day as new referrals arrive.
* A MIP model (time-indexed, with binary start variables) would give provable optimality gaps for small instances.
* Breaks in treatment, twice-daily fractionation and patient time preferences are not modelled yet.
