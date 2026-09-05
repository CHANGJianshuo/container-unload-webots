# Container Unloading Robot — Webots

Autonomous truck-container unloading: a mecanum mobile platform with a UR10e
arm and vacuum gripper detects stacked cartons with Mask R-CNN, picks them
from the stack face, and palletizes them in layers.

Result: **6/6 cartons palletized in two layers, fully autonomous** at
**1.59 boxes/min** (226s sim), mission self-terminates when the container
is empty.

![Demo](media/demo.gif)

*(robot camera view inset top-left; full video: `media/demo_small.mp4`)*

![CNN detection](media/cnn_detection.png)

## Hardware (simulation)

| Component | Model |
|---|---|
| Arm | Universal Robots UR10e (official Webots model, 1.3m reach) |
| Base | Custom heavy platform (150kg, low CoM) on official youBot mecanum wheels |
| Gripper | Webots native `VacuumGripper` device (physical suction, presence feedback) |
| Camera | RGB `Camera` + `RangeFinder` depth, 640x480, mast-mounted |
| Localization | `GPS` + `InertialUnit` |

### Single-controller architecture

`UR10eArm.proto` is the official UR10e converted from `Robot` to `Solid`
("proto surgery"), so the arm's six motors belong to the platform robot —
wheels, arm, vacuum, and cameras are all driven by **one controller**, no
inter-robot messaging.

## Pipeline

```
SCAN   PID-drive to scan pose, fold arm out of the camera frustum
DETECT Mask R-CNN (trained on real SCD warehouse data, segm AP 90.7,
       zero fine-tuning for sim) -> masks -> median depth -> 3D centers
PICK   stage ready->pre->push toward the carton face, vacuum on during
       the push, presence-verified grip, retreat, high carry
DRIVE  PID on GPS feedback, heading locked, base actively holds position
       while the arm moves (mecanum rollers are free-rolling)
PLACE  overhead pi-swing of the shoulder pan (box arcs above the mast),
       lower onto the pallet slot, release, layer-by-layer stacking
```

## Lighting robustness (vision experiment)

Detection scored against supervisor ground truth (6 cartons) under six
lighting conditions — ambient luminosity sweep plus a directional sun for
side/back light (`ABLATE=1` reproduces this):

| Condition | Recall | Precision | 3D loc. error | Mean conf. |
|---|---|---|---|---|
| bright (2.0x) | 5/6 | 0.83 | 42 mm | 0.92 |
| normal | **6/6** | **1.00** | 20 mm | 0.97 |
| dim (0.35x) | 5/6 | 0.83 | 33 mm | 0.95 |
| very dim (0.12x) | 5/6 | 0.83 | 15 mm | 0.88 |
| side sun | 6/6 | 0.86 | 19 mm | 0.90 |
| back sun | 5/6 | 0.83 | 14 mm | 0.86 |

![Lighting ablation](media/lighting_ablation.png)

The SCD-trained Mask R-CNN holds 83–100% recall across a 16x luminosity
range and adversarial sun angles with zero sim fine-tuning; confidence
degrades gracefully (0.97 → 0.86). Raw numbers: `media/lighting_ablation.csv`.

## Randomized robustness trials

`RAND=<seed>` jitters every carton column in depth (±5cm), lateral offset
(±2cm) and yaw (±0.1 rad) before the mission. **5/5 seeds completed 30/30
boxes** at 1.27–1.54 boxes/min. Failure recovery is closed-loop: vacuum
presence is checked through transport, so a dropped box is re-detected and
re-picked instead of being silently lost (seed 3 recovered from two
in-transit drops).

## Key engineering notes

- **Kinematics from the proto, verified against ground truth.** The joint
  chain (incl. two fixed Ry(90°) link rotations) was extracted from
  `UR10e.proto` and validated with a supervisor probe: 5mm FK error at zero,
  per-joint sign checks. IK is damped least-squares (Levenberg-Marquardt) on
  position + tool-axis direction: 140/140 pick poses, 100/100 place poses.
- **IK solutions are filtered** (no chain point below the floor or past the
  carton face plane) and seeded with the current configuration for path
  continuity — no motion planner needed for this structured task.
- **Arm reaction pushes a free-rolling mecanum base** (0.4m drift measured);
  fixed with an active position-hold loop during every arm motion.
- Mecanum mixing and wheel contact properties come from the official Webots
  youBot model.

## Evidence by role

- **Vision**: Mask R-CNN carton segmentation (real-data trained, zero-shot
  to sim), 3D localization from masked depth, lighting ablation with
  ground-truth scoring (83–100% recall over 16x luminosity).
- **Arm control**: proto-derived kinematics validated against ground truth
  (5mm), LM-damped IK with workspace/collision filtering, per-segment joint
  coordinates + timing exported to `traj.csv`, confined-space approach
  gating against the carton face plane.
- **Mobile base**: mecanum kinematics, PID navigation with heading hold,
  active base position-hold against arm reaction forces, base-arm
  coordination (base repositions per pick/place; throughput 1.5 boxes/min).

## Run

```bash
# Webots R2025a, plus: torch, detectron2, opencv (for the CNN; the controller
# falls back to depth clustering without them)
webots worlds/container.wbt                      # GUI
webots --batch --minimize --mode=fast worlds/container.wbt   # headless-ish
```

Controller python is configured in `controllers/unload/runtime.ini`.
Detection overlays are saved as `controllers/unload/scan_*.png` each cycle.

Modes (env vars): `MOVIE=1` records the mission to `media/demo.mp4`;
`ABLATE=1` runs the lighting-robustness experiment; `PROBE=1` runs the
kinematics ground-truth probe.

Every arm motion is logged to `controllers/unload/traj.csv` — per-segment
joint coordinates + TCP world position + sim timestamps. The mission
prints throughput (boxes/min) on completion.

## Layout

```
worlds/container.wbt        scene: container, 6 cartons, pallet, robot
protos/UR10eArm.proto       UR10e as a Solid sub-assembly (single-controller)
controllers/unload/         mission FSM controller
lib/ur_kinematics.py        FK/IK from the proto chain (LM, validated)
lib/cnn_detect.py           Mask R-CNN wrapper (reuses parcel_detection)
lib/grid_planner.py         Dijkstra on a 2D occupancy grid
lib/mecanum.py              wheel mixing (official youBot formula)
```
