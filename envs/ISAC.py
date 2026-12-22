import numpy as np
from config.params import (PTX, GT, GR, GC, LAMBDA, SIGMA0, N0, H, SNR_MIN,
                           SIGMA_R2_0, SIGMA_THETA2_0, B, TAU_COMM, DT,
                           BEAM_HALF_WIDTH)


def slant_range(uav_pos2d, ground_pos2d) -> float:
    d = np.asarray(ground_pos2d, dtype=float) - np.asarray(uav_pos2d, dtype=float)
    return max(float(np.sqrt(d @ d + H * H)), 1e-3)


def radar_snr(uav_pos2d, ground_pos2d) -> float:
    """SNR = Ptx Gt Gr lambda^2 sigma / ((4 pi)^3 r^4 N0), r the slant range."""
    r = slant_range(uav_pos2d, ground_pos2d)
    return PTX * GT * GR * LAMBDA**2 * SIGMA0 / ((4 * np.pi) ** 3 * r**4 * N0)


# Largest slant range at which SNR >= SNR_MIN, and its horizontal equivalent.
R_TRACK_SLANT = (PTX * GT * GR * LAMBDA**2 * SIGMA0 / ((4 * np.pi) ** 3 * N0 * SNR_MIN)) ** 0.25
R_TRACK_HORIZ = float(np.sqrt(max(R_TRACK_SLANT**2 - H**2, 0.0)))


def measure(uav_pos2d, true_pos2d, rng):
    """Range-bearing measurement (horizontal range and bearing); noise set by SNR."""
    d = np.asarray(true_pos2d) - np.asarray(uav_pos2d)
    r, th = max(float(np.hypot(*d)), 1e-3), float(np.arctan2(d[1], d[0]))
    snr = radar_snr(uav_pos2d, true_pos2d)
    # The radar's angular error is defined in the beam; projected onto the
    # horizontal plane it grows as slant / horizontal range near nadir.
    sl = slant_range(uav_pos2d, true_pos2d)
    R = np.diag([SIGMA_R2_0 / snr, SIGMA_THETA2_0 / snr * (sl / max(r, 1.0)) ** 2])
    z = np.array([r + np.sqrt(R[0, 0]) * rng.standard_normal(),
                  th + np.sqrt(R[1, 1]) * rng.standard_normal()])
    return z, R, snr


def in_beam(uav_pos2d, aim_pos2d, true_pos2d) -> bool:
    """True if the target lies within the narrow beam pointed at aim_pos2d."""
    u = np.array([*uav_pos2d, H])
    a = np.array([*aim_pos2d, 0.0]) - u
    t = np.array([*true_pos2d, 0.0]) - u
    c = float(a @ t / (np.linalg.norm(a) * np.linalg.norm(t) + 1e-12))
    return np.arccos(np.clip(c, -1.0, 1.0)) <= BEAM_HALF_WIDTH


def uplink_rate(uav_pos2d, bs_pos2d) -> float:
    d = np.asarray(uav_pos2d) - np.asarray(bs_pos2d)
    d3 = np.sqrt(d @ d + H * H)
    h = GT * GC * LAMBDA**2 / ((4 * np.pi) ** 2 * d3**2)
    gamma = PTX * h / N0
    return (TAU_COMM / DT) * B * np.log2(1.0 + gamma)
