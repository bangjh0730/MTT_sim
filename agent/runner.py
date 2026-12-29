"""Runs one mission: environment truth + agent in the loop."""
import numpy as np

from config.params import DT
from envs.schedule import DisturbanceSchedule


def run_mission(env, agent, seed, q_true, T=None, diagnostics=False, p_birth=None):
    T = env.T if T is None else T
    schedule = DisturbanceSchedule(seed, T) if p_birth is None else DisturbanceSchedule(seed, T, p_birth)
    obs = env.reset(seed=seed, q_true=q_true)
    agent.reset(env, q_true)
    diag = None
    if diagnostics:
        from agent.diagnostics import Diagnostics
        diag = Diagnostics()
    for _ in range(T):
        cmds = agent.step(obs)
        obs = env.step(cmds, schedule)
        if diag is not None:
            diag.step(env, agent, cmds, obs)
    agent.step(obs)                      # ingest the last slot (rescues credited)
    m = env.metrics()
    chains = {}
    for _, _, ch, _ in agent.chain_log:
        chains[ch] = chains.get(ch, 0) + 1
    m.update({"n_events": agent.n_events, "n_kept": agent.n_kept,
              "events": dict(agent.event_counts),
              "mean_decision_ms": 1e3 * float(np.mean(agent.decision_times)) if agent.decision_times else 0.0,
              "q_true": q_true, "p_birth": p_birth, "q_final": agent.corrector.q_hat,
              "chains": chains})
    if diag is not None:
        m["diagnostics"] = diag.summary()
    return m
