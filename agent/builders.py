"""Builders: who chooses among the feasible building steps at an event.

  RLBuilder         the learned policy (proposed)
  HeuristicBuilder  hand-designed scores with fixed weights (GRSTAPS-style
                    heuristic baseline; also usable as a warm start)
Both compose the plan from the same task schemas through BuildState.
"""
import numpy as np

from config.params import MAX_BUILD_STEPS
from agent.encoding import encode
from agent.task_model import Candidate
from config.params import CHECK_DELAYS


def _forced(state, cands):
    """Used only past the step cap: close open rescue preconditions, then finish."""
    g = [c for c in cands if c.kind == "track" and c.arrival]
    if g:
        return min(g, key=lambda c: (c.feats[2], c.start))
    f = [c for c in cands if c.kind == "finish"]
    return f[0] if f else None


class RLBuilder:
    def __init__(self, policy, greedy=True):
        self.policy = policy
        self.greedy = greedy

    def decide_replan(self, state, agent):
        """At a trigger: keep the current plan (False) or rebuild it (True)."""
        cands = [Candidate("keep"), Candidate("replan")]
        obs = encode(state, cands)
        a, logp, v = self.policy.act(obs, greedy=self.greedy)
        if agent.recorder is not None:
            agent.recorder.add(obs, a, logp, v, state.s.now, phi=len(state.s.tracks))
        return a == 1

    def choose_check_delay(self, state, agent):
        """"self" mode: when to look at the state again (one of CHECK_DELAYS, s)."""
        cands = [Candidate("wait", feats=(0.0, d, 0.0, 0.0, 0.0)) for d in CHECK_DELAYS]
        obs = encode(state, cands)
        a, logp, v = self.policy.act(obs, greedy=self.greedy)
        if agent.recorder is not None:
            agent.recorder.add(obs, a, logp, v, state.s.now, phi=len(state.s.tracks))
        return CHECK_DELAYS[a]

    def build(self, state, agent):
        while not state.finished:
            cands = state.candidates()
            if not cands:
                break
            if state.steps >= 3 * MAX_BUILD_STEPS:
                c = _forced(state, cands)
                if c is None:
                    break
                state.apply(c)
                continue
            if len(cands) == 1:
                state.apply(cands[0])
                continue
            obs = encode(state, cands)
            a, logp, v = self.policy.act(obs, greedy=self.greedy)
            if agent.recorder is not None:
                agent.recorder.add(obs, a, logp, v, state.s.now, phi=len(state.s.tracks))
            state.apply(cands[a])
        return state.plan


class HeuristicBuilder:
    """Greedy best-first with a fixed weighted score per candidate."""
    W_RESCUE, W_TRACK, W_SCAN, W_TRAVEL, W_LATE = 1.0, 0.6, 2.0, 0.3, 0.5

    def score(self, c, cands_by_target):
        travel, offset, late, slack, value = c.feats
        if c.kind == "track" and c.arrival:
            return 10.0 - self.W_LATE * late / 60.0 - self.W_TRAVEL * travel / 60.0
        if c.kind == "rescue":
            return 2.0 + self.W_RESCUE * value - self.W_TRAVEL * travel / 60.0
        if c.kind == "track":
            return 1.0 + self.W_TRACK * value - self.W_TRAVEL * travel / 60.0
        if c.kind == "scan":
            return 0.1 + self.W_SCAN * value - 0.05 * travel / 60.0
        return 0.0                    # finish

    def build(self, state, agent):
        while not state.finished:
            cands = state.candidates()
            if not cands:
                break
            if state.steps >= 3 * MAX_BUILD_STEPS:
                c = _forced(state, cands)
                if c is None:
                    break
                state.apply(c)
                continue
            by_t = {}
            for c in cands:
                if c.target is not None:
                    by_t.setdefault(c.target, []).append(c)
            scores = [self.score(c, by_t) for c in cands]
            best = cands[int(np.argmax(scores))]
            if max(scores) <= 0.0 and any(c.kind == "finish" for c in cands):
                best = [c for c in cands if c.kind == "finish"][0]
            state.apply(best)
        return state.plan
