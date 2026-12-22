"""Extended Kalman filter for range-bearing measurements of a CV target.

The process noise intensity q is passed in, because the filter runs with the
agent's current estimate of q, not with the true value.
"""
import numpy as np
from config.params import F_MAT, q_mat


def _inv2x2(M):
    det = M[0, 0] * M[1, 1] - M[0, 1] * M[1, 0]
    return np.array([[M[1, 1], -M[0, 1]], [-M[1, 0], M[0, 0]]]) / det


def h_meas(mu, uav_pos2d):
    dx, dy = mu[0] - uav_pos2d[0], mu[1] - uav_pos2d[1]
    return np.array([max(np.hypot(dx, dy), 1e-3), np.arctan2(dy, dx)])


def jacobian(mu, uav_pos2d):
    dx, dy = mu[0] - uav_pos2d[0], mu[1] - uav_pos2d[1]
    r2 = max(dx * dx + dy * dy, 1e-6)
    r = np.sqrt(r2)
    return np.array([[dx / r, dy / r, 0.0, 0.0],
                     [-dy / r2, dx / r2, 0.0, 0.0]])


def predict(mu, Sigma, q):
    return F_MAT @ mu, F_MAT @ Sigma @ F_MAT.T + q_mat(q)


def update(mu_pred, Sigma_pred, uav_pos2d, z, R):
    """Returns (mu, Sigma, innovation, innovation covariance)."""
    H = jacobian(mu_pred, uav_pos2d)
    S = H @ Sigma_pred @ H.T + R
    K = Sigma_pred @ H.T @ _inv2x2(S)
    inn = z - h_meas(mu_pred, uav_pos2d)
    inn[1] = (inn[1] + np.pi) % (2.0 * np.pi) - np.pi
    mu = mu_pred + K @ inn
    I_KH = np.eye(4) - K @ H
    Sigma = I_KH @ Sigma_pred @ I_KH.T + K @ R @ K.T      # Joseph form
    return mu, Sigma, inn, S


def init_from_measurement(z, R, uav_pos2d, sigma_v2):
    """Track initialization from the first (detection) measurement."""
    r, th = z
    p = uav_pos2d + r * np.array([np.cos(th), np.sin(th)])
    J = np.array([[np.cos(th), -r * np.sin(th)],
                  [np.sin(th),  r * np.cos(th)]])
    P = J @ R @ J.T + 1.0 * np.eye(2)
    Sigma = np.zeros((4, 4))
    Sigma[:2, :2] = P
    Sigma[2, 2] = Sigma[3, 3] = sigma_v2
    return np.array([p[0], p[1], 0.0, 0.0]), Sigma
