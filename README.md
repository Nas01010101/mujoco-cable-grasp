# Friction grasp of a MuJoCo `<composite type="cable">` — minimal, verified reference

A self-contained MuJoCo model + script that **pinches a composite cable with a
parallel-jaw gripper and lifts it under gravity using a real friction grasp** — no
`<weld>`, no `<equality><connect>`. The cable is held by nothing but the pad↔cable
normal-force contacts; if the pinch slips, the cable falls. That is the honest test.

Answers [google-deepmind/mujoco Discussion #3296](https://github.com/google-deepmind/mujoco/discussions/3296).

- **Tested with:** MuJoCo **3.4.0** (Python bindings, `mujoco.__version__ == "3.4.0"`), macOS.
- **Headless:** verification is purely numerical; no display needed.

```
python3 grasp_demo.py            # runs the sequence, prints metrics, exits nonzero on failure
python3 grasp_demo.py --video grasp.mp4   # optional visual (mujoco.Renderer + imageio)
python3 ablation.py              # the Q2/Q3 parameter sweep (evidence behind the tables)
```

## What it does

`cable_grasp.xml`:
- A `<composite type="cable" curve="0 s 0" count="31 1 1" initial="free">` cable (the
  `mujoco.elasticity.cable` plugin, bend/twist as in the official `cable.xml`). The cable
  lies along **+Y**, capsule radius 5 mm, ~47 g. `initial="free"` gives the first body a
  free joint, so the **entire cable is unanchored** — only the gripper can hold it.
- A parallel-jaw gripper: two box pads on opposing **X** slide joints (close transverse to
  the cable axis), mounted on a base on a **Z** slide joint (lift). Three `position`
  actuators: two jaws + the lift.

`grasp_demo.py` scripts: **settle** (cable falls to floor) → **descend** (jaws straddle a
mid-span segment) → **close** (controlled pinch) → **dwell** → **lift** (slow ramp) →
**hold + measure**.

## Verified result (default config, `grasp_demo.py`)

```
pad-cable contacts:        24  (L=12  R=12)        <- balanced two-sided pinch
normal force mean/min:     0.923 / 0.922 N
mean |contact normal . x|: 1.000   (1 = pure transverse pinch, 0 = scoop/drape)
both pads in contact:      100% of hold
slip of grasped segment:   0.67 mm
cable slide through jaws:   0.67 mm   (no lengthwise pull-through)
lift of lowest vertex:     337 mm off the floor
RESULT: SLIP-FREE FRICTION GRASP
```

The verification is **fail-closed**: it asserts (a) no NaN/divergence, (b) real pad↔cable
contacts with nonzero normal force held throughout, (c) **both** pads in contact >90% of
the hold, (d) contact normals transverse (`|n·x| > 0.7`) — this is what distinguishes a
genuine pinch from a *scoop* (cable riding on a pad bottom, normal along Z) or a *drape*
(one-sided rest). During development the first "passing" run was exactly such a scoop
artifact (jaws jammed on the floor and never closed); these checks were added to catch it.

### Why this is a genuine friction grasp (not a geometric trap)

The holding capacity obeys Coulomb's law `F_hold ≈ μ·N`, measured directly:

| cable weight (mN) | × default | result | lift |
|---|---|---|---|
| 462  | 1× | HOLD | 338 mm |
| 925  | 2× | HOLD | 296 mm |
| 1387 | 3× | HOLD | 251 mm |
| 1849 | 4× | HOLD | 223 mm |
| 2311 | 5× | **SLIP** | falls |

With per-side normal force ≈0.49 N and μ=2.0, the two-sided friction ceiling is ≈1.95 N,
and the grasp fails right where the cable weight crosses ~1.85–2.3 N. The load is **shear**
(gravity is tangential to the vertical pad faces), so this is the hard case the asker
cares about, and it is friction — not interference — doing the work. (Confirmed by the
`pyramidal`-cone control below: same geometry, but the cable falls.)

## Q2 — which contact settings actually HOLD a cable under gravity?

From `ablation.py` (one knob at a time off the verified baseline; HOLD = lifted >30 mm,
slide <20 mm, both pads in contact). **Surprising bottom line: the single decisive knob is
the friction cone, not the exotic solver settings.**

| knob | values tried | result | verdict |
|---|---|---|---|
| **`cone`** | `pyramidal` → **SLIP (falls)**; `elliptic` → **HOLD** | decisive | **Use `cone="elliptic"`.** Pyramidal's faceted cone leaks tangential force and the cable slides out — this is the classic failure of prior attempts (#677, #1480). |
| `impratio` | 1, 5, 30, 100 (with elliptic) | **no difference** | Once the cone is elliptic, impratio did **not** change the outcome here. (High impratio is still cheap insurance against pyramidal-style slip, but it was *not* the thing that mattered.) |
| **`condim`** | 1 → SLIP; 3, 4, 6 → HOLD | matters | **condim ≥ 3** (need tangential friction). 4/6 add torsional/rolling but were not required to hold; 4 gave marginally cleaner tracking than 3. |
| **`friction` (slide μ)** | 0.3 → SLIP; ≥0.5 → HOLD | matters | μ ≳ 0.5 holds the light cable; higher μ widens the load margin (see weight table). Baseline uses μ=2.0. |
| `noslip_iterations` | 0, 1, 5, 20, 50 | **no difference** | **noslip did NOT matter** for this static hold — 0 iterations holds identically to 50. (It can still help suppress micro-creep in longer/heavier runs, but it is not load-bearing here. We keep 20 as cheap insurance.) |
| `integrator` | `Euler`, `implicitfast`, `implicit` | all HOLD | Not decisive. `implicitfast` is preferred for stability with the stiff cable plugin, but Euler held at timestep 5e-4. |
| pad `solref` | 0.005→0.04 timeconst | all HOLD | Softer pad contact → slightly lower normal force and more slide (0.5→1.3 mm) but still holds. Baseline `0.015 1` is a good compromise (firm seat, stable). |

**Practical recipe (the part that transfers):**
1. `<option cone="elliptic">` — **this is the one that decides hold vs slip.**
2. `condim ≥ 3` on the pad↔cable contact (default cable geoms are `condim="1"` = frictionless — *that* is why the stock `cable.xml` and condim-1 cable demos can only push, never grasp).
3. Sliding friction μ ≳ 0.5 (use ~1–2 for margin).
4. Enough pinch force that `μ·N` exceeds the suspended cable weight — it is a Coulomb budget, size N to the load.
5. small timestep (5e-4) + `implicitfast` for stability with the stiff plugin (not strictly required to hold, but keeps things clean).

`impratio` and `noslip_iterations` are commonly cited as the fix; **in this static-hold
case they were not** — the cone type was. Reported honestly because rigid-body grasp advice
genuinely does not transfer cleanly here.

## Q3 — does the cable plugin's bend/twist fight a static pinch?

**No — and counter-intuitively, a *stiffer* cable is easier to lift cleanly.** Sweeping
the plugin stiffness (baseline `bend=4e6`, `twist=1e7` Pa):

| param | value | result | slide | lift |
|---|---|---|---|---|
| `bend` | 4e5 | HOLD | 1.9 mm | 245 mm |
| `bend` | 4e6 (default) | HOLD | 0.7 mm | 338 mm |
| `bend` | 4e7 | HOLD | **0.2 mm** | **385 mm** |
| `twist` | 1e6 / 1e7 / 1e8 | HOLD | 0.7 mm | 338 mm (no change) |

- **Bending does not fight the pinch.** A stiffer cable transmits the lift through the
  grasp better (less local sag at the jaws → cleaner tracking, higher effective lift, less
  slide). A *softer* cable sags more under its own weight beside the jaws, which slightly
  increases slide and lowers the net lift — the opposite of "stiffness fights the grip".
- **Twist is irrelevant** to a static transverse pinch (the grasp does not load the
  torsional DOF), so there is no need for local softening or sub-stepping on its account.
- So the answer to "worth local softer bend / more iterations / sub-stepping?": **not for
  holding.** Don't soften the bend — if anything, keep it stiff. No sub-stepping needed at
  dt=5e-4; the bend/twist torques are easily dominated by a modest pinch normal force.

## Honest verdict

This **is a true slip-free friction grasp** within a clearly measured envelope:

- ✅ Real two-sided pad↔cable normal-force contacts (verified: balanced L/R count and
  force, normals along the pinch axis), so the **normal-force field needed for tactile
  sensing is present and directly readable** (`mj_contactForce` per contact; see
  `pad_cable_contacts` in `grasp_demo.py`).
- ✅ The grasped segment does not slip out (0.67 mm slip, 0.67 mm lengthwise slide over a
  2.5 s lift+hold), and the whole 47 g cable rises 337 mm off the floor held by friction
  alone.
- ✅ Coulomb-correct: holding capacity scales as μ·N and the grasp fails predictably when
  the suspended weight exceeds ≈ μ·N (≈4× the default cable's weight here). It is **not** a
  geometric trap — the `pyramidal`-cone control slips with identical geometry.

**Limits (stated plainly):** the demonstrated grip holds ≈2 N of shear (default pinch,
μ=2). Heavier or longer cables (more weight hanging below the grasp) slip — raise N
(squeeze harder) or μ to extend the envelope. The result is a clean reference for *how to
get a holding friction grasp*, not a claim that this geometry holds arbitrary loads.

## Files
- `cable_grasp.xml` — the model (tuning choices commented inline).
- `grasp_demo.py` — headless run + fail-closed numeric verification; `--video out.mp4` optional.
- `ablation.py` — the Q2/Q3 parameter sweep that produced the tables above.
