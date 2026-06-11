"""UR10e kinematics built from the exact joint chain of the Webots proto.

Chain extracted from UR10e.proto (translation == anchor for every joint;
links 2 and 4 carry a fixed Ry(90deg) mounting rotation, so q=0 is the real-UR
"stretched horizontal" pose — verified against supervisor ground truth to 5mm):
    J1 axis z, t=(0, 0,      0.181)
    J2 axis y, t=(0, 0.176,  0)
    J3 axis y, t=(0,-0.137,  0.613)
    J4 axis y, t=(0, 0,      0.571)
    J5 axis z, t=(0, 0.135,  0)
    J6 axis y, t=(0, 0,      0.12)
    toolSlot   t=(0, 0.12,   0)        (orientation = wrist_3 frame)

TCP adds the suction-cup length along tool +y. The suction direction is the
tool frame +y axis.

IK: damped least-squares on a 6-vector error
    [ position error (3) ; cross(current_tool_dir, target_tool_dir) (3) ]
which constrains position fully and the tool axis direction (5 DOF total) —
exactly what suction needs; the free roll about the cup axis is left to the
optimizer.
"""
import numpy as np

# (axis, translation, fixed link rotation about y after the joint)
CHAIN = [
    ("z", np.array([0.0, 0.0, 0.181]), 0.0),
    ("y", np.array([0.0, 0.176, 0.0]), 1.570796),
    ("y", np.array([0.0, -0.137, 0.613]), 0.0),
    ("y", np.array([0.0, 0.0, 0.571]), 1.570796),
    ("z", np.array([0.0, 0.135, 0.0]), 0.0),
    ("y", np.array([0.0, 0.0, 0.12]), 0.0),
]
CUP_LEN = 0.05
TOOL_T = np.array([0.0, 0.12 + CUP_LEN, 0.0])   # TCP at the cup face
TOOL_DIR_LOCAL = np.array([0.0, 1.0, 0.0])      # suction axis in tool frame

JOINT_NAMES = ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
               "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"]
# per-joint motor limits from the Webots proto (elbow is +/- pi)
import numpy as _np
LIMITS = _np.array([6.28, 6.28, 3.14, 6.28, 6.28, 6.28])


def _wrap(q):
    """Map each revolute joint into (-pi, pi] — identical pose, and safely
    inside every Webots motor limit."""
    return (np.asarray(q) + np.pi) % (2 * np.pi) - np.pi


def _rot(axis, q):
    c, s = np.cos(q), np.sin(q)
    if axis == "z":
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    if axis == "y":
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def chain_points(q):
    """Positions of every joint origin + TCP in the arm base frame (8 x 3).
    Used for cheap collision sanity checks on IK solutions."""
    R = np.eye(3)
    p = np.zeros(3)
    pts = [p.copy()]
    for (axis, t, fixed), qi in zip(CHAIN, q):
        p = p + R @ t
        pts.append(p.copy())
        R = R @ _rot(axis, qi)
        if fixed:
            R = R @ _rot("y", fixed)
    pts.append(p + R @ TOOL_T)
    return np.array(pts)


def fk(q):
    """6 joint angles -> (tcp_position, tool_direction) in arm base frame."""
    R = np.eye(3)
    p = np.zeros(3)
    for (axis, t, fixed), qi in zip(CHAIN, q):
        p = p + R @ t
        R = R @ _rot(axis, qi)
        if fixed:
            R = R @ _rot("y", fixed)
    tcp = p + R @ TOOL_T
    return tcp, R @ TOOL_DIR_LOCAL


def ik(target_pos, target_dir, seed=None, iters=120, tol=1e-4, damping=1e-3):
    """Solve for joints placing TCP at target_pos with suction axis along
    target_dir (unit vector). Returns q (6,) or None."""
    target_pos = np.asarray(target_pos, float)
    d = np.asarray(target_dir, float)
    d = d / np.linalg.norm(d)
    q = np.array(seed if seed is not None else [0, -1.2, 1.8, -0.6, 1.57, 0], float)

    def err(qv):
        p, td = fk(qv)
        rot = np.cross(td, d)
        if td @ d < -0.5 and np.linalg.norm(rot) < 0.1:
            rot = np.array([0.5, 0.5, 0.0])  # kick out of the anti-parallel trap
        return np.concatenate([target_pos - p, rot])

    lam = damping
    e = err(q)
    for _ in range(iters):
        if np.linalg.norm(e[:3]) < tol and np.linalg.norm(e[3:]) < 1e-3:
            return _wrap(q)
        # numeric Jacobian of err w.r.t. q
        J = np.zeros((6, 6))
        h = 1e-6
        for j in range(6):
            dq = q.copy()
            dq[j] += h
            J[:, j] = (err(dq) - e) / h
        # Levenberg-Marquardt: accept step only if the error decreases
        for _ in range(8):
            step = np.linalg.solve(J.T @ J + lam * np.eye(6), J.T @ e)
            q_new = np.clip(q - step, -LIMITS, LIMITS)
            e_new = err(q_new)
            if np.linalg.norm(e_new) < np.linalg.norm(e):
                q, e = q_new, e_new
                lam = max(lam * 0.5, 1e-6)
                break
            lam *= 5.0
        else:
            break  # stuck even with heavy damping

    e = err(q)
    if np.linalg.norm(e[:3]) < 5e-3 and np.linalg.norm(e[3:]) < 5e-2:
        return _wrap(q)
    return None


DEFAULT_SEEDS = [
    [0, -1.2, 1.8, -0.6, 1.57, 0],     # forward, elbow up
    [0, -0.6, 1.2, -0.6, 1.57, 0],
    [3.0, -1.2, 1.8, -0.6, 1.57, 0],   # backward
    [-3.0, -1.2, 1.8, -0.6, 1.57, 0],  # backward, other pan
    [1.57, -1.2, 1.8, -0.6, 1.57, 0],  # sideways
    [0, -1.6, 2.4, -0.8, 1.57, 0],
]


def solve(target_pos, target_dir, seeds=None, validate=None):
    """Try seeds in order; return the first solution that passes `validate`."""
    if seeds is None:
        seeds = DEFAULT_SEEDS
    for s in seeds:
        q = ik(target_pos, target_dir, seed=s)
        if q is not None and (validate is None or validate(q)):
            return q
    rng = np.random.default_rng(1)
    for _ in range(15):  # random restarts as a fallback
        q = ik(target_pos, target_dir, seed=rng.uniform(-2.5, 2.5, 6))
        if q is not None and (validate is None or validate(q)):
            return q
    return None


if __name__ == "__main__":
    # sanity: zero pose should be a vertical "candle"
    p, d = fk(np.zeros(6))
    print("q=0  tcp:", p.round(4), " dir:", d.round(3))

    # roundtrip tests
    rng = np.random.default_rng(0)
    ok = 0
    for _ in range(20):
        q0 = rng.uniform(-1.5, 1.5, 6)
        p0, d0 = fk(q0)
        q1 = solve(p0, d0)
        if q1 is not None:
            p1, d1 = fk(q1)
            if np.linalg.norm(p1 - p0) < 5e-3 and d1 @ d0 > 0.99:
                ok += 1
    print(f"IK roundtrip: {ok}/20")

    # task poses
    for name, pos, dr in [
        ("front-pick", [0.9, 0.0, 0.45], [1, 0, 0]),
        ("front-high", [0.8, 0.2, 0.75], [1, 0, 0]),
        ("place-down-back", [-0.7, 0.0, 0.35], [0, 0, -1]),
    ]:
        q = solve(pos, dr)
        if q is None:
            print(f"{name}: FAILED")
        else:
            p, d = fk(q)
            print(f"{name}: ok  pos_err={np.linalg.norm(p - pos)*1000:.1f}mm "
                  f"dir_dot={d @ np.array(dr, float):.3f}")
