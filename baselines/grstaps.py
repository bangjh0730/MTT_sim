"""Messing et al., "GRSTAPS," IJRR 2022 -- planning heuristic on the proposed task model.

GRSTAPS plans to satisfy the goal (here: every detected target rescued) and guides its
allocation search with TETAQ = a * APR + (1 - a) * NSQ, where
  APR  = share of the required capabilities not yet covered by the allocation   (eq. 5)
  NSQ  = (C - C_best) / (C_worst - C_best), the normalized schedule completion    (eq. 6)
The builder below adds, at each step, the candidate with the lowest TETAQ:
  APR  after the step = open requirements / all requirements, where requirements are
       one rescue per detected target and one arrival track per planned rescue;
  NSQ  = completion time of the candidate subtask, normalized between the earliest and
       latest completion among the candidates of the same kind.
UAVs without track subtasks are given a scan of the region with the most expected
undetected targets, since GRSTAPS has no search capability of its own.
"""
import numpy as np

from config.params import MAX_BUILD_STEPS

A = 0.5      # TETAQ weight between APR and NSQ


class GRSTAPSBuilder:
    def build(self, state, agent):
        while not state.finished:
            cands = state.candidates()
            if not cands:
                break
            if state.steps >= 3 * MAX_BUILD_STEPS:
                fin = [c for c in cands if c.kind == "finish"]
                if fin:
                    state.apply(fin[0])
                    break
            work = [c for c in cands if c.kind in ("rescue", "track")]
            if work:
                state.apply(min(work, key=lambda c: self.tetaq(state, c, work)))
                continue
            scans = [c for c in cands if c.kind == "scan"]
            if scans:     # idle UAVs search the most promising region (nearest on ties)
                state.apply(max(scans, key=lambda c: (c.feats[4], -c.feats[0])))
                continue
            state.apply([c for c in cands if c.kind == "finish"][0])
        return state.plan

    def tetaq(self, state, c, work):
        live = state.plan.live()
        n_targets = len(state.s.tracks)
        rescues = [r for r in live if r.kind == "rescue"]
        req = n_targets + len(rescues)
        open_ = (n_targets - len(rescues)) + len(state.open_arrivals())
        if c.kind == "rescue":
            req, open_ = req + 1, open_          # one rescue requirement met, one arrival opened
        elif c.arrival:
            open_ -= 1
        apr = open_ / max(req, 1)
        same = [w.end for w in work if w.kind == c.kind and w.arrival == c.arrival]
        lo, hi = min(same), max(same)
        nsq = 0.0 if hi - lo < 1e-9 else (c.end - lo) / (hi - lo)
        return A * apr + (1 - A) * nsq
