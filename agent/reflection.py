"""Feedback: correction of the agent's motion model from its own prediction errors.

The process noise intensity q is re-estimated by covariance matching on the
innovation sequence: if innovations are larger than the filter's innovation
covariance predicts, the agent's q is too small, and vice versa. The median of the
normalized innovation squared (NIS) over a sliding window is compared with its
expected value under a consistent filter (median of chi-square with 2 degrees of
freedom, 1.386); the median keeps re-acquisitions after long gaps from dominating.

Modes (for the ablation):
  fixed  - q stays at the prior, in the filter and in the world model
  filter - corrected q is used by the filter only
  full   - corrected q is used by the filter and the world model (proposed)
  oracle - the true q is used everywhere (upper bound)
"""
from collections import deque

import numpy as np

from config.params import Q_PRIOR, Q_ADAPT_WINDOW, Q_ADAPT_RATE, Q_BOUNDS

NIS_MEDIAN = 2.0 * np.log(2.0)    # median of chi-square(2)


class MotionModelCorrector:
    def __init__(self, mode: str = "full", q_true: float = None):
        assert mode in ("fixed", "filter", "full", "oracle")
        self.mode = mode
        self.q_true = q_true
        self.q_hat = q_true if mode == "oracle" else Q_PRIOR
        self.window = deque(maxlen=Q_ADAPT_WINDOW)
        self.history = []

    def observe(self, nis_list, t) -> None:
        if self.mode in ("fixed", "oracle"):
            return
        for _, v in nis_list:
            self.window.append(v)
        if len(self.window) >= Q_ADAPT_WINDOW // 2 and nis_list:
            ratio = float(np.median(self.window)) / NIS_MEDIAN
            self.q_hat = float(np.clip(self.q_hat * ratio ** Q_ADAPT_RATE, *Q_BOUNDS))
            self.history.append((t, self.q_hat))

    @property
    def q_filter(self) -> float:
        return self.q_hat

    @property
    def q_model(self) -> float:
        if self.mode == "filter":
            return Q_PRIOR
        return self.q_hat
