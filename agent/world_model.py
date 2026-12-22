"""World model of the agent: predictions it plans with.

Everything here uses the agent's own estimate of the motion model (q_model), which
may be wrong and is corrected online by the feedback loop (agent/reflection.py).
"""
import numpy as np

from config.params import (DT, H, V_MAX, V_TEAM, XI, T_SURV, MAP_SIZE, R_D,
                           BEAM_HALF_WIDTH, REACQ_K, P_BIRTH, REGION_GRID,
                           CELL_SIZE, STANDOFF, f_mat, q_mat)

# Radius of the narrow-beam footprint around the target from the measuring standoff.
FOOTPRINT = float(np.hypot(H, STANDOFF)) * np.tan(BEAM_HALF_WIDTH)


def propagate_cov(Sigma: np.ndarray, dt_s: float, q: float) -> np.ndarray:
    F = f_mat(dt_s)
    return F @ Sigma @ F.T + q_mat(q, dt_s)


def pos_sigma_max(Sigma: np.ndarray) -> float:
    return float(np.sqrt(max(np.linalg.eigvalsh(Sigma[:2, :2])[-1], 0.0)))


_TAU = np.arange(0.0, 600.0 + 1e-9, 0.5)


def reacquire_time(Sigma: np.ndarray, q: float, horizon: float = 600.0) -> float:
    """Seconds from now until the predicted position spread no longer fits in the
    narrow beam (REACQ_K-sigma > footprint). 0 if it already does not fit.

    Per axis, the CV model gives var(tau) = P_pp + 2 tau P_pv + tau^2 P_vv + q tau^3 / 3.
    """
    lim = (FOOTPRINT / REACQ_K) ** 2
    tau = _TAU[_TAU <= horizon]
    worst = 0.0
    out = horizon
    for a, v in ((0, 2), (1, 3)):
        var = Sigma[a, a] + 2 * tau * Sigma[a, v] + tau**2 * Sigma[v, v] + q * tau**3 / 3.0
        over = np.nonzero(var > lim)[0]
        if over.size:
            out = min(out, float(tau[over[0]]))
    return out


def post_measurement_cov(Sigma_pred: np.ndarray) -> np.ndarray:
    """Approximate covariance right after a narrow-beam measurement: position
    pinned to a few metres, velocity uncertainty reduced."""
    S = Sigma_pred.copy()
    S[:2, :] = 0.0
    S[:, :2] = 0.0
    S[0, 0] = S[1, 1] = 2.0
    S[2:, 2:] = 0.5 * Sigma_pred[2:, 2:]
    return S


def uav_travel(p_from, p_to) -> float:
    return float(np.linalg.norm(np.asarray(p_to) - np.asarray(p_from))) / V_MAX


def team_travel(p_from, p_to) -> float:
    return float(np.linalg.norm(np.asarray(p_to) - np.asarray(p_from))) / V_TEAM


def survival_utility(age_s: float) -> float:
    return float(np.exp(-age_s / XI)) if age_s <= T_SURV else 0.0


class RegionBelief:
    """Expected number of undetected targets per cell. Births add mass uniformly;
    a wide-beam pass of a UAV clears the cells it covers."""

    def __init__(self, map_size: float = MAP_SIZE):
        self.n = int(round(map_size / CELL_SIZE))
        self.map_size = map_size
        c = (np.arange(self.n) + 0.5) * CELL_SIZE
        self.cx, self.cy = np.meshgrid(c, c, indexing="ij")
        self.mass = np.zeros((self.n, self.n))
        self.rs = self.n // REGION_GRID          # cells per region side
        self.n_regions = REGION_GRID * REGION_GRID

    def step(self, wide_beam_positions) -> None:
        # births spread uniformly; undetected targets older than T_SURV drop out
        self.mass = self.mass * np.exp(-DT / T_SURV) + P_BIRTH / self.mass.size
        for p in wide_beam_positions:
            d2 = (self.cx - p[0]) ** 2 + (self.cy - p[1]) ** 2
            self.mass[d2 <= R_D ** 2] = 0.0

    def region_cells(self, r: int):
        a, b = divmod(r, REGION_GRID)
        return slice(a * self.rs, (a + 1) * self.rs), slice(b * self.rs, (b + 1) * self.rs)

    def region_mass(self, r: int) -> float:
        sx, sy = self.region_cells(r)
        return float(self.mass[sx, sy].sum())

    def region_centre(self, r: int) -> np.ndarray:
        a, b = divmod(r, REGION_GRID)
        w = self.map_size / REGION_GRID
        return np.array([(a + 0.5) * w, (b + 0.5) * w])

    def best_cell_in_region(self, r: int, from_pos) -> np.ndarray:
        """Centre of the most promising cell of region r (ties broken by distance)."""
        sx, sy = self.region_cells(r)
        m = self.mass[sx, sy]
        cx, cy = self.cx[sx, sy], self.cy[sx, sy]
        d = np.hypot(cx - from_pos[0], cy - from_pos[1])
        score = m - 1e-9 * d
        idx = np.unravel_index(np.argmax(score), m.shape)
        return np.array([cx[idx], cy[idx]])
