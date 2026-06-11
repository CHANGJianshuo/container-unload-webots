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
PLACE_STOP_X = -0.55
RELEASE_GAP = 0.015

ARM_OFFSET = np.array([-0.08, 0.0, 0.045])   # arm base in robot frame
ROBOT_Z = 0.103

TUCK = [0.0, -2.1, 2.4, -0.3, 1.57, 0.0]
CARRY = [0.0, -1.5, 2.2, -0.7, 1.57, 0.0]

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
            if np.max(np.abs(self.arm_joints() - np.asarray(q))) < 0.01:
                done = True
                break
        self.drive(0, 0, 0)
        if not done:
            print(f"[arm] timeout, err={np.max(np.abs(self.arm_joints() - np.asarray(q))):.3f}")
        return done

    def tcp_target(self, world_pos, direction, seeds=None):
        """World-frame TCP target -> joint solution (heading assumed ~0)."""
        base_world = np.array([*self.pos(), ROBOT_Z]) + ARM_OFFSET
        local = np.asarray(world_pos, float) - base_world
        return urk.solve(local, direction, seeds=seeds)

    def arm_to(self, world_pos, direction, speed=1.2, seeds=None):
        q = self.tcp_target(world_pos, direction, seeds)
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
        self.rgb.saveImage(os.path.join(os.path.dirname(__file__), "scan.png"), 90)
        self.depth.disable()
        self.rgb.disable()

        fov = self.depth.getFov()
        fx = (w / 2.0) / np.tan(fov / 2.0)
        fy = fx
        cx, cy = w / 2.0, h / 2.0

        # subsample, build world points (camera at +0.26,+0.40 of robot, looks +x)
        stride = 4
        vs, us = np.mgrid[0:h:stride, 0:w:stride]
        dd = d[::stride, ::stride]
        valid = np.isfinite(dd) & (dd > 0.2) & (dd < 7.5)

        cam_world = np.array([*self.pos(), ROBOT_Z]) + np.array([0.26, 0.0, 0.40])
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

        pre = [face_x - 0.12, box[1], box[2]]
        if not self.arm_to(pre, [1, 0, 0]):
            self.arm_goto(TUCK)
            return False
        self.vacuum.turnOn()   # suction live during the push (like a real system)
        push = [face_x + 0.015, box[1], box[2]]
        if not self.arm_to(push, [1, 0, 0], speed=0.4):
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
        self.arm_goto(CARRY, speed=0.9)
        return True

    def place(self, slot_idx):
        layer, pos_in_layer = divmod(slot_idx, len(SLOT_YS))
        sy = SLOT_YS[pos_in_layer]
        sz = PALLET_TOP + layer * (BOX + 0.003) + BOX / 2 + RELEASE_GAP
        print(f"  place slot {slot_idx} (layer {layer}, y={sy})")

        self.nav(PLACE_STOP_X, sy)
        above = [SLOT_X, sy, sz + 0.18]
        if not self.arm_to(above, [0, 0, -1]):
            print("  place IK failed, releasing forward")
            self.vacuum.turnOff()
            return False
        self.arm_to([SLOT_X, sy, sz], [0, 0, -1], speed=0.35)
        self.vacuum.turnOff()
        self.step(int(600 / self.dt))
        self.arm_to(above, [0, 0, -1], speed=0.8)
        self.arm_goto(TUCK, speed=0.9)
        return True

    def calibrate_tcp(self):
        """Compare FK prediction against the actual vacuum node position."""
        node = self.robot.getFromDevice(self.vacuum)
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

    # ---------------- mission ----------------
    def run(self, max_cycles=6):
        print("[rig] start")
        self.arm_goto(TUCK)
        self.calibrate_tcp()
        placed = 0
        for cycle in range(max_cycles):
            print(f"--- cycle {cycle + 1} ---")
            self.nav(*SCAN_POS)
            boxes = self.detect_boxes()
            print(f"  detected {len(boxes)} boxes")
            if not boxes:
                print("  container empty")
                break
            if not self.pick(boxes[0]):
                continue
            if self.place(placed):
                placed += 1
        print(f"=== DONE: {placed} boxes palletized ===")
        while True:
            self.step(50)


if __name__ == "__main__":
    Rig().run()
