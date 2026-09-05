"""Container unloading controller: mecanum rig + UR10e + VacuumGripper.

One controller drives everything (the arm is a Solid sub-assembly, so all
motors belong to this Robot). Full cycle:

    SCAN -> detect boxes (depth) -> NAV -> front-face suction pick
         -> retreat -> NAV to pallet -> place (lower, release) -> repeat
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "lib"))
from controller import Supervisor  # noqa: E402  (Webots API)

import mecanum  # noqa: E402
import ur_kinematics as urk  # noqa: E402

# ---------------- scene constants (world frame) ----------------
BOX = 0.25
SCAN_POS = (1.45, 0.0)
DETECT_X = (1.8, 4.95)
DETECT_Y = (-1.15, 1.15)
DETECT_Z = (0.05, 1.0)

PALLET_TOP = 0.14
SLOT_X = -1.05
SLOT_YS = [-0.27, 0.0, 0.27]
PLACE_STOP_X = -0.38   # chassis tail just clears the pallet edge
RELEASE_GAP = 0.015

ARM_OFFSET = np.array([-0.08, 0.0, 0.045])   # arm base in robot frame
ROBOT_Z = 0.103

# FK-verified compact fold: out of the camera frustum, inside the footprint,
# reachable from both the carry pose and the spawn pose
TUCK = [0.0, -1.6, -0.1, -0.5, 1.57, 0.0]

V_MAX, VY_MAX = 0.7, 0.45
NAV_TOL = 0.03


class Rig:
    def __init__(self):
        self.robot = Supervisor()
        self.dt = int(self.robot.getBasicTimeStep())

        self.wheels = []
        for i in range(1, 5):
            w = self.robot.getDevice(f"wheel{i}")
            w.setPosition(float("inf"))
            w.setVelocity(0)
            self.wheels.append(w)

        self.arm_motors, self.arm_sensors = [], []
        for n in urk.JOINT_NAMES:
            m = self.robot.getDevice(n)
            m.setVelocity(1.2)
            s = self.robot.getDevice(n + "_sensor")
            s.enable(self.dt)
            self.arm_motors.append(m)
            self.arm_sensors.append(s)

        self.gps = self.robot.getDevice("gps")
        self.gps.enable(self.dt)
        self.imu = self.robot.getDevice("imu")
        self.imu.enable(self.dt)

        self.rgb = self.robot.getDevice("rgb")
        self.depth = self.robot.getDevice("depth")

        self.vacuum = self.robot.getDevice("vacuum")
        self.vacuum.enablePresence(self.dt)

        try:
            from cnn_detect import CartonDetector
            self.cnn = CartonDetector()
        except Exception as exc:
            print(f"[cnn] unavailable ({exc}), using depth clustering")
            self.cnn = None

        self.step()

    # ---------------- primitives ----------------
    def step(self, n=1):
        for _ in range(n):
            if self.robot.step(self.dt) == -1:
                sys.exit(0)

    def pos(self):
        x, y, _ = self.gps.getValues()
        return np.array([x, y])

    def yaw(self):
        return self.imu.getRollPitchYaw()[2]

    def drive(self, vx, vy, omega):
        for w, s in zip(self.wheels, mecanum.wheel_speeds(vx, vy, omega)):
            w.setVelocity(max(-14.0, min(14.0, s)))

    def stop(self):
        self.drive(0, 0, 0)
        self.step(5)

    def nav(self, tx, ty, tol=NAV_TOL, timeout=40.0):
        """PID drive to world (tx, ty), heading held at 0."""
        steps = int(timeout * 1000 / self.dt)
        for _ in range(steps):
            x, y = self.pos()
            ex, ey = tx - x, ty - y
            if abs(ex) < tol and abs(ey) < tol:
                break
            vx = max(-V_MAX, min(V_MAX, 1.8 * ex))
            vy = max(-VY_MAX, min(VY_MAX, 1.8 * ey))
            omega = -2.0 * self.yaw()
            self.drive(vx, vy, omega)
            self.step()
        self.stop()
        p = self.pos()
        print(f"  [nav] target=({tx:.2f},{ty:.2f}) reached=({p[0]:.2f},{p[1]:.2f}) yaw={self.yaw():.2f}")
        return p

    def arm_joints(self):
        return np.array([s.getValue() for s in self.arm_sensors])

    def arm_goto(self, q, speed=1.2, timeout=8.0):
        """Position-command all joints, wait for convergence (sensor feedback).
        While the arm moves, the base actively holds its position — arm
        reaction forces otherwise push the free-rolling mecanum platform."""
        anchor = self.pos()
        self._segment = getattr(self, "_segment", 0) + 1
        for m, qi in zip(self.arm_motors, q):
            m.setVelocity(speed)
            m.setPosition(float(qi))
        steps = int(timeout * 1000 / self.dt)
        done = False
        for _ in range(steps):
            x, y = self.pos()
            hx = max(-0.3, min(0.3, 2.5 * (anchor[0] - x)))
            hy = max(-0.3, min(0.3, 2.5 * (anchor[1] - y)))
            self.drive(hx, hy, -2.0 * self.yaw())
            self.step()
            self.log_traj()
            if np.max(np.abs(self.arm_joints() - np.asarray(q))) < 0.01:
                done = True
                break
        self.drive(0, 0, 0)
        if not done:
            print(f"[arm] timeout, err={np.max(np.abs(self.arm_joints() - np.asarray(q))):.3f}")
        return done

    def log_traj(self):
        """Append (segment, sim time, joint coords, TCP world pos) to traj.csv —
        the per-segment spatial-coordinates + timing record of every arm motion."""
        if not hasattr(self, "_traj"):
            self._traj = open(os.path.join(os.path.dirname(__file__), "traj.csv"), "w")
            self._traj.write("segment,t,q1,q2,q3,q4,q5,q6,tcp_x,tcp_y,tcp_z\n")
        q = self.arm_joints()
        tcp = np.array([*self.pos(), ROBOT_Z]) + ARM_OFFSET + urk.fk(q)[0]
        self._traj.write(f"{self._segment},{self.robot.getTime():.3f},"
                         + ",".join(f"{v:.4f}" for v in q) + ","
                         + ",".join(f"{v:.4f}" for v in tcp) + "\n")

    def tcp_target(self, world_pos, direction, x_max_world=None):
        """World-frame TCP target -> joint solution (heading assumed ~0).

        Solutions are filtered: no chain point below the floor, and no joint
        (except wrist/TCP) past `x_max_world` (e.g. the carton face plane).
        The current configuration is the first IK seed for path continuity.
        """
        base_world = np.array([*self.pos(), ROBOT_Z]) + ARM_OFFSET
        local = np.asarray(world_pos, float) - base_world
        x_max_local = None if x_max_world is None else x_max_world - base_world[0]

        def ok(q):
            pts = urk.chain_points(q)
            if pts[:, 2].min() < -0.20:           # floor is at -0.251
                return False
            if x_max_local is not None and pts[:6, 0].max() > x_max_local:
                return False
            return True

        seeds = [self.arm_joints().tolist()] + urk.DEFAULT_SEEDS
        return urk.solve(local, direction, seeds=seeds, validate=ok)

    def arm_to(self, world_pos, direction, speed=1.2, x_max_world=None):
        q = self.tcp_target(world_pos, direction, x_max_world)
        if q is None:
            base_world = np.array([*self.pos(), ROBOT_Z]) + ARM_OFFSET
            local = np.asarray(world_pos, float) - base_world
            print(f"[arm] IK failed world={np.round(world_pos, 3)} local={np.round(local, 3)}")
            return False
        return self.arm_goto(q, speed=speed)

    # ---------------- perception ----------------
    def detect_boxes(self):
        """Depth-based detection. Returns list of box centers (world frame),
        sorted top-layer-first then right-first (-y)."""
        self.depth.enable(self.dt)
        self.rgb.enable(self.dt)
        self.step(5)

        w, h = self.depth.getWidth(), self.depth.getHeight()
        d = np.array(self.depth.getRangeImage(), dtype=np.float32).reshape(h, w)
        bgr = np.frombuffer(self.rgb.getImage(), np.uint8).reshape(h, w, 4)[:, :, :3].copy()
        self._scan_id = getattr(self, "_scan_id", -1) + 1
        self.depth.disable()
        self.rgb.disable()

        fov = self.depth.getFov()
        fx = (w / 2.0) / np.tan(fov / 2.0)
        fy = fx
        cx, cy = w / 2.0, h / 2.0

        cam_world = np.array([*self.pos(), ROBOT_Z]) + np.array([0.26, 0.0, 0.40])

        if self.cnn is not None:
            dets = self.cnn.detect(bgr)
            try:
                import cv2
                from cnn_detect import draw
                cv2.imwrite(os.path.join(os.path.dirname(__file__),
                                         f"scan_{self._scan_id}.png"), draw(bgr, dets))
            except Exception:
                pass
            boxes = []
            for mask, (u, v), score in dets:
                md = d[mask]
                md = md[np.isfinite(md) & (md > 0.2) & (md < 7.5)]
                if len(md) < 30:
                    continue
                dm = float(np.median(md))
                X = cam_world[0] + dm + BOX / 2
                Y = cam_world[1] - (u - cx) * dm / fx
                Z = cam_world[2] - (v - cy) * dm / fy
                if (DETECT_X[0] < X < DETECT_X[1] and DETECT_Y[0] < Y < DETECT_Y[1]
                        and DETECT_Z[0] < Z < DETECT_Z[1]):
                    boxes.append(np.array([X, Y, Z]))
            if boxes:
                boxes.sort(key=lambda b: (-b[2], b[1]))
                return boxes
            print("  [cnn] nothing usable, falling back to depth clustering")

        # ---- depth-clustering fallback ----
        # subsample, build world points (camera at +0.26,+0.40 of robot, looks +x)
        stride = 4
        vs, us = np.mgrid[0:h:stride, 0:w:stride]
        dd = d[::stride, ::stride]
        valid = np.isfinite(dd) & (dd > 0.2) & (dd < 7.5)

        X = cam_world[0] + dd
        Y = cam_world[1] - (us - cx) * dd / fx
        Z = cam_world[2] - (vs - cy) * dd / fy

        m = (valid & (X > DETECT_X[0]) & (X < DETECT_X[1])
             & (Y > DETECT_Y[0]) & (Y < DETECT_Y[1])
             & (Z > DETECT_Z[0]) & (Z < DETECT_Z[1]))
        pts = np.stack([X[m], Y[m], Z[m]], axis=1)
        if len(pts) < 30:
            return []

        # nearest face band
        front_x = np.percentile(pts[:, 0], 5)
        face = pts[pts[:, 0] < front_x + 0.08]

        # greedy clustering in (y, z)
        clusters = []
        for p in face:
            for c in clusters:
                if abs(p[1] - c["y"] / c["n"]) < 0.16 and abs(p[2] - c["z"] / c["n"]) < 0.16:
                    c["y"] += p[1]; c["z"] += p[2]; c["x"] += p[0]; c["n"] += 1
                    break
            else:
                clusters.append({"x": p[0], "y": p[1], "z": p[2], "n": 1})

        boxes = []
        for c in clusters:
            if c["n"] < 15:
                continue
            boxes.append(np.array([c["x"] / c["n"] + BOX / 2,
                                   c["y"] / c["n"], c["z"] / c["n"]]))
        boxes.sort(key=lambda b: (-b[2], b[1]))
        return boxes

    # ---------------- skills ----------------
    def pick(self, box):
        face_x = box[0] - BOX / 2
        print(f"  pick box at {np.round(box, 3)}")
        self.nav(face_x - 0.85, box[1])

        gate = face_x - 0.04
        ready = [face_x - 0.50, box[1], box[2] + 0.25]
        if not self.arm_to(ready, [1, 0, 0], x_max_world=gate):
            self.arm_goto(TUCK)
            return False
        pre = [face_x - 0.12, box[1], box[2]]
        if not self.arm_to(pre, [1, 0, 0], speed=0.8, x_max_world=gate):
            self.arm_goto(TUCK)
            return False
        self.vacuum.turnOn()   # suction live during the push (like a real system)
        push = [face_x + 0.015, box[1], box[2]]
        if not self.arm_to(push, [1, 0, 0], speed=0.4, x_max_world=gate):
            self.vacuum.turnOff()
            self.arm_goto(TUCK)
            return False

        for _ in range(60):
            self.step()
            if self.vacuum.getPresence():
                break
        if not self.vacuum.getPresence():
            print("  no suction contact, extra push")
            self.arm_to([face_x + 0.02, box[1], box[2]], [1, 0, 0], speed=0.3)
            for _ in range(60):
                self.step()
                if self.vacuum.getPresence():
                    break
        if not self.vacuum.getPresence():
            print("  PICK FAILED (no presence)")
            self.vacuum.turnOff()
            self.arm_goto(TUCK)
            return False
        print("  suction ON")

        self.arm_to([face_x - 0.35, box[1], box[2] + 0.03], [1, 0, 0], speed=0.8)
        rp = self.pos()  # carry pose: box held high in front (clears the mast)
        carry = [rp[0] + ARM_OFFSET[0] + 0.45, rp[1], ROBOT_Z + ARM_OFFSET[2] + 0.75]
        self.arm_to(carry, [1, 0, 0], speed=0.9)
        return True

    def place(self, slot_idx):
        layer, pos_in_layer = divmod(slot_idx, len(SLOT_YS))
        sy = SLOT_YS[pos_in_layer]
        sz = PALLET_TOP + layer * (BOX + 0.003) + BOX / 2 + RELEASE_GAP
        print(f"  place slot {slot_idx} (layer {layer}, y={sy})")

        self.nav(PLACE_STOP_X, sy, timeout=60.0)
        if not self.vacuum.getPresence():
            print("  box lost in transit, re-detecting")
            return False

        # swing the held box over the top: pure shoulder-pan rotation at height,
        # so the box arcs well above the mast and chassis
        q = self.arm_joints()
        q_swing = q.copy()
        q_swing[0] = q[0] + np.pi if q[0] < 0.5 else q[0] - np.pi
        if not self.arm_goto(q_swing, speed=0.8, timeout=10.0):
            print("  swing blocked, releasing here")
            self.vacuum.turnOff()
            return False

        # higher layers shrink the IK workspace: fall back to a lower hover
        # and, if needed, pull the slot toward the robot (still on the pallet)
        above = None
        for hover, sx in ((0.20, SLOT_X), (0.12, SLOT_X),
                          (0.20, SLOT_X + 0.12), (0.12, SLOT_X + 0.12)):
            if self.tcp_target([sx, sy, sz + hover], [0, 0, -1]) is not None:
                above = [sx, sy, sz + hover]
                break
        if not self.vacuum.getPresence():
            print("  box lost during swing, re-detecting")
            self.vacuum.turnOff()
            return False
        if above is None:
            print("  place IK failed, releasing here")
            self.vacuum.turnOff()
            return False
        # IK feasibility is pre-checked, so a failure here is a motion
        # timeout — retry once slower before giving up
        if not self.arm_to(above, [0, 0, -1]) and \
                not self.arm_to(above, [0, 0, -1], speed=0.6):
            print("  place approach blocked, releasing here")
            self.vacuum.turnOff()
            return False
        self.arm_to([above[0], sy, sz], [0, 0, -1], speed=0.35)
        self.vacuum.turnOff()
        self.step(int(600 / self.dt))
        self.arm_to(above, [0, 0, -1], speed=0.8)

        # swing the empty arm back to the front, still at height
        q = self.arm_joints()
        q_back = q.copy()
        q_back[0] = q[0] - np.pi if q[0] > 0.5 else q[0] + np.pi
        self.arm_goto(q_back, speed=0.9, timeout=10.0)
        return True

    def calibrate_tcp(self):
        """Compare FK prediction against the actual vacuum node position."""
        try:
            node = self.robot.getFromDef("VAC")
        except Exception as exc:
            print(f"[calib] skipped: {exc}")
            return
        if node is None:
            print("[calib] vacuum node not accessible")
            return
        q = self.arm_joints()
        tcp_local, tool_dir = urk.fk(q)
        base_world = np.array([*self.pos(), ROBOT_Z]) + ARM_OFFSET
        pred = base_world + tcp_local - tool_dir * urk.CUP_LEN  # node origin
        actual = np.array(node.getPosition())
        print(f"[calib] vacuum node pred={np.round(pred, 3)} "
              f"actual={np.round(actual, 3)} err={np.linalg.norm(pred - actual)*1000:.0f}mm")

    def probe_signs(self):
        """Empirically determine each joint's rotation sign: move one joint
        at a time, compare the actual vacuum node position with FK at +q/-q."""
        node = self.robot.getFromDef("VAC")
        base_world = np.array([*self.pos(), ROBOT_Z]) + ARM_OFFSET

        def node_pred(q):
            tcp, tool_dir = urk.fk(q)
            return base_world + tcp - tool_dir * urk.CUP_LEN

        zero = np.zeros(6)
        self.arm_goto(zero, timeout=12.0)
        actual0 = np.array(node.getPosition())
        print(f"[probe] zero pose: pred={np.round(node_pred(zero),3)} actual={np.round(actual0,3)} "
              f"err={np.linalg.norm(node_pred(zero)-actual0)*1000:.0f}mm")

        for i in range(6):
            q = zero.copy(); q[i] = 0.5
            self.arm_goto(q, timeout=12.0)
            actual = np.array(node.getPosition())
            ep = np.linalg.norm(node_pred(q) - actual)
            qm = zero.copy(); qm[i] = -0.5
            em = np.linalg.norm(node_pred(qm) - actual)
            verdict = "+" if ep < em else "-"
            print(f"[probe] joint{i+1} ({urk.JOINT_NAMES[i]}): "
                  f"err(+)={ep*1000:.0f}mm err(-)={em*1000:.0f}mm -> sign {verdict}")
            self.arm_goto(zero, timeout=12.0)
        sys.exit(0)

    # ---------------- lighting ablation (vision experiment) ----------------
    def lighting_ablation(self):
        """Detection robustness vs lighting: vary ambient luminosity and add a
        directional sun (side / back light), score Mask R-CNN against
        supervisor ground truth. Saves media/lighting_ablation.{png,csv}."""
        import cv2
        from cnn_detect import draw

        conds = [
            ("bright",   2.0, 0.0, (0, 0, -1)),
            ("normal",   1.0, 0.0, (0, 0, -1)),
            ("dim",      0.35, 0.0, (0, 0, -1)),
            ("very dim", 0.12, 0.0, (0, 0, -1)),
            ("side sun", 0.25, 1.6, (0, -1, -0.4)),
            ("back sun", 0.25, 1.6, (-1, 0, -0.3)),
        ]
        bg = self.robot.getFromDef("BGLIGHT")
        sun = self.robot.getFromDef("SUN")
        gt = [np.array(self.robot.getFromDef(f"B{i}").getPosition())
              for i in range(6)]

        self.nav(*SCAN_POS)
        self.arm_goto(TUCK)
        self.rgb.enable(self.dt)
        self.depth.enable(self.dt)

        w, h = self.depth.getWidth(), self.depth.getHeight()
        fov = self.depth.getFov()
        fx = (w / 2.0) / np.tan(fov / 2.0)
        cx, cy = w / 2.0, h / 2.0
        cam_world = np.array([*self.pos(), ROBOT_Z]) + np.array([0.26, 0.0, 0.40])

        panels, rows = [], []
        for name, lum, sun_i, sun_dir in conds:
            bg.getField("luminosity").setSFFloat(lum)
            sun.getField("intensity").setSFFloat(sun_i)
            sun.getField("direction").setSFVec3f(list(sun_dir))
            self.step(15)

            bgr = np.frombuffer(self.rgb.getImage(), np.uint8).reshape(h, w, 4)[:, :, :3].copy()
            d = np.array(self.depth.getRangeImage(), dtype=np.float32).reshape(h, w)
            dets = self.cnn.detect(bgr) if self.cnn else []

            matched, errs, scores = set(), [], []
            for mask, (u, v), score in dets:
                md = d[mask]
                md = md[np.isfinite(md) & (md > 0.2) & (md < 7.5)]
                if len(md) < 30:
                    continue
                dm = float(np.median(md))
                c = np.array([cam_world[0] + dm + BOX / 2,
                              cam_world[1] - (u - cx) * dm / fx,
                              cam_world[2] - (v - cy) * dm / fx])
                dists = [np.linalg.norm(c - g) for g in gt]
                j = int(np.argmin(dists))
                if dists[j] < 0.15 and j not in matched:
                    matched.add(j)
                    errs.append(dists[j])
                scores.append(score)

            rec = len(matched) / len(gt)
            prec = len(matched) / max(1, len(dets))
            err_mm = 1000 * float(np.mean(errs)) if errs else float("nan")
            sc = float(np.mean(scores)) if scores else float("nan")
            rows.append((name, lum, sun_i, len(dets), rec, prec, err_mm, sc))
            print(f"[ablate] {name:9s} lum={lum:.2f} sun={sun_i:.1f} "
                  f"dets={len(dets)} recall={rec:.2f} prec={prec:.2f} "
                  f"err={err_mm:.0f}mm score={sc:.2f}")

            vis = draw(bgr, dets)
            cv2.putText(vis, f"{name}  recall {len(matched)}/{len(gt)}",
                        (10, h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            panels.append(vis)

        grid = np.vstack([np.hstack(panels[:3]), np.hstack(panels[3:])])
        media = os.path.join(os.path.dirname(__file__), "..", "..", "media")
        cv2.imwrite(os.path.join(media, "lighting_ablation.png"),
                    cv2.resize(grid, (0, 0), fx=0.5, fy=0.5))
        with open(os.path.join(media, "lighting_ablation.csv"), "w") as f:
            f.write("condition,luminosity,sun,detections,recall,precision,err_mm,mean_score\n")
            for r in rows:
                f.write(f"{r[0]},{r[1]},{r[2]},{r[3]},{r[4]:.3f},{r[5]:.3f},{r[6]:.1f},{r[7]:.3f}\n")
        print("[ablate] saved media/lighting_ablation.png + .csv")
        sys.exit(0)

    # ---------------- mission ----------------
    def run(self, max_cycles=8):
        print("[rig] start")
        if os.environ.get("MOVIE"):
            out = os.path.join(os.path.dirname(__file__), "..", "..", "media", "demo.mp4")
            self.robot.movieStartRecording(out, 1280, 720, 0, 95, 2, False)
            print("[rig] recording demo.mp4 (2x)")
        if os.environ.get("PROBE"):
            self.probe_signs()
        if os.environ.get("ABLATE"):
            self.lighting_ablation()
        if os.environ.get("RAND"):
            # randomized trial: jitter each carton column in depth, lateral
            # offset and yaw (top box follows its column so the stack rests)
            rng = np.random.RandomState(int(os.environ["RAND"]))
            for i, y0 in enumerate([-0.3, 0.0, 0.3]):
                dx = rng.uniform(-0.05, 0.05)
                dy = rng.uniform(-0.02, 0.02)
                th = rng.uniform(-0.1, 0.1)
                for j, z in ((i, 0.125), (i + 3, 0.3765)):
                    node = self.robot.getFromDef(f"B{j}")
                    node.getField("translation").setSFVec3f([4.0 + dx, y0 + dy, z])
                    node.getField("rotation").setSFRotation([0, 0, 1, th])
                    node.resetPhysics()
            print(f"[rand] seed {os.environ['RAND']}")
            self.step(20)
        self.arm_goto(TUCK)
        self.calibrate_tcp()
        placed = 0
        t0 = self.robot.getTime()
        for cycle in range(max_cycles):
            print(f"--- cycle {cycle + 1} ---")
            self.nav(*SCAN_POS)
            self.arm_goto(TUCK, speed=0.9)
            boxes = self.detect_boxes()
            print(f"  detected {len(boxes)} boxes")
            if not boxes:
                print("  container empty")
                break
            if not self.pick(boxes[0]):
                continue
            if self.place(placed):
                placed += 1
        elapsed = self.robot.getTime() - t0
        print(f"=== DONE: {placed} boxes palletized in {elapsed:.0f}s sim "
              f"({placed / (elapsed / 60):.2f} boxes/min) ===")
        if hasattr(self, "_traj"):
            self._traj.flush()
        if os.environ.get("MOVIE"):
            self.robot.movieStopRecording()
            self.step(100)   # let the encoder flush
            print("[rig] movie saved")
        while True:
            self.step(50)


if __name__ == "__main__":
    Rig().run()
