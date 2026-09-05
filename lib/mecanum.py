"""Mecanum wheel mixing — formula and wheel order from the official Webots
youBot controller (wheel1 FR, wheel2 FL, wheel3 RR, wheel4 RL)."""

WHEEL_RADIUS = 0.05
LX, LY = 0.30, 0.158
K = LX + LY


def wheel_speeds(vx, vy, omega):
    """Body twist (m/s, m/s, rad/s) -> 4 wheel angular velocities (rad/s)."""
    return [
        (vx + vy + K * omega) / WHEEL_RADIUS,   # wheel1 front-right
        (vx - vy - K * omega) / WHEEL_RADIUS,   # wheel2 front-left
        (vx - vy + K * omega) / WHEEL_RADIUS,   # wheel3 rear-right
        (vx + vy - K * omega) / WHEEL_RADIUS,   # wheel4 rear-left
    ]
