"""Builds the agent or baseline selected on the command line.

  rl         proposed agent (learned policy builds the plan)          results/policy.pt
  heuristic  proposed task model, hand-weighted scores (not a paper baseline)
  grstaps    proposed task model, GRSTAPS TETAQ heuristic (Messing et al., IJRR 2022)
  tase       fixed subtask chains, graph RL (Yu et al., IEEE TASE 2025) results/fixed_chain.pt
  reimer     section sweep + nearest-first teams (Reimer et al.)
  bgdts      section sweep + belief-gated dispatch (Li et al., IEEE TVT 2026)
"""
import os

import torch

from config.params import REPLAN_GATE, RL_EVENT_MODE

BUILDERS = ("rl", "heuristic", "grstaps", "tase", "reimer", "bgdts")


def make_agent(name, save="./results", q_mode="full", event_mode=None, checkpoint=None):
    if event_mode is None:      # the learned agent decides when to reason; baselines use events
        event_mode = RL_EVENT_MODE if name == "rl" else "event"
    if name == "reimer":
        from baselines.reimer import ReimerBaseline
        return ReimerBaseline(q_mode=q_mode)
    if name == "bgdts":
        from baselines.bgdts import BGDTSBaseline
        return BGDTSBaseline(q_mode=q_mode)

    from agent.agent import Agent
    if name in ("rl", "tase"):
        from agent.builders import RLBuilder
        from agent.policy import BuilderPolicy
        pol = BuilderPolicy()
        ck = checkpoint or ("fixed_chain.pt" if name == "tase" else "policy.pt")
        pol.load_state_dict(torch.load(os.path.join(save, ck)))
        pol.eval()
        builder = RLBuilder(pol, greedy=True)
    elif name == "grstaps":
        from baselines.grstaps import GRSTAPSBuilder
        builder = GRSTAPSBuilder()
    else:
        from agent.builders import HeuristicBuilder
        builder = HeuristicBuilder()
    return Agent(builder, q_mode=q_mode, event_mode=event_mode, fixed_chain=(name == "tase"),
                 replan_gate=(name == "rl" and REPLAN_GATE))
