"""Baselines from published work, each kept in its own module.

  reimer   Reimer et al. (A2G-Coord, greedy algorithm): fixed section sweep per UAV,
           teams visit detected targets nearest-first; no dedicated tracking.
  bgdts    Li et al., IEEE TVT 2026 (BG-DTS): belief-gated team dispatch. Li et al.
           assign UAVs with a learned policy, so the UAV side here is Reimer's sweep.
  grstaps  Messing et al., IJRR 2022 (GRSTAPS): the task model of the proposed agent,
           planned with GRSTAPS's TETAQ heuristic instead of the learned policy.
  tase     Yu et al., IEEE TASE 2025: event-triggered graph RL over fixed subtask
           chains = the proposed policy trained and run with --fixed_chain.
"""
