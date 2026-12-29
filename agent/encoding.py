"""State graph of a planning step, as tensors for the policy.

Node types: target, region, uav, team (plus a global vector). Each candidate
action references at most one entity node (target or region) and one executor
node (uav or team) and carries pair features computed by the world model.
"""
import numpy as np
import torch

from config.params import (DT, MAP_SIZE, V_MAX_TARGET, T_SURV, T_SLOTS, MAX_BUILD_STEPS,
                           Q_PRIOR)
from agent.task_model import KINDS, EVENT_TYPES
from agent.world_model import reacquire_time, survival_utility

TARGET_DIM, REGION_DIM, UAV_DIM, TEAM_DIM = 11, 4, 4, 4
GLOBAL_DIM = 6 + len(EVENT_TYPES) + 2
PAIR_DIM = 6
KIND_IDX = {k: i for i, k in enumerate(KINDS)}


def _t(x, d):
    return torch.tensor(np.asarray(x, dtype=np.float32).reshape(-1, d))


def encode(state, cands):
    s, plan = state.s, state.plan
    L = MAP_SIZE
    tids = sorted(s.tracks)
    t_index = {k: j for j, k in enumerate(tids)}
    planned_rescue = {r.target for r in plan.live() if r.kind == "rescue"}

    tf = []
    for k in tids:
        tr = s.tracks[k]
        age = s.now - state.t0(k)
        subs = plan.of_target(k)
        tf.append([tr.mu[0] / L, tr.mu[1] / L, tr.mu[2] / V_MAX_TARGET, tr.mu[3] / V_MAX_TARGET,
                   np.log10(max(tr.trace_pos, 1e-2)) / 4.0,
                   min(reacquire_time(tr.Sigma, s.q_model), 300.0) / 60.0,
                   (T_SURV - age) / T_SURV, survival_utility(age),
                   float(k in planned_rescue),
                   float(any(c.kind == "track" and c.arrival for c in subs)),
                   sum(c.kind == "track" and not c.arrival for c in subs) / 3.0])
    rf = [[*(s.belief.region_centre(r) / L), s.belief.region_mass(r),
           float(any(c.kind == "scan" and c.region == r for c in plan.live()))]
          for r in range(s.belief.n_regions)]
    uids, gids = sorted(s.uav_pos), sorted(s.team_pos)
    uf = []
    for i in uids:
        tl = plan.uav_timeline(i)
        free = (tl[-1].end - s.now) if tl else 0.0
        uf.append([s.uav_pos[i][0] / L, s.uav_pos[i][1] / L, free / 60.0, len(tl) / 3.0])
    gf = []
    for g in gids:
        free = state.team_free(g)[0] - s.now
        gf.append([s.team_pos[g][0] / L, s.team_pos[g][1] / L, free / 60.0,
                   len(plan.team_queue(g)) / 2.0])
    glob = [s.now / (T_SLOTS * DT), np.log10(s.q_model / Q_PRIOR), len(tids) / 10.0,
            len(state.open_arrivals()) / 3.0, state.steps / MAX_BUILD_STEPS,
            float(state.fixed_chain),
            *[min(state.events.get(e, 0), 3) / 3.0 for e in EVENT_TYPES],
            min(state.since_rebuild, 300.0) / 60.0, min(state.since_check, 60.0) / 20.0]

    kind, ent_type, ent_idx, ex_type, ex_idx, pair = [], [], [], [], [], []
    for c in cands:
        kind.append(KIND_IDX[c.kind])
        if c.target is not None:
            ent_type.append(1); ent_idx.append(t_index[c.target])
        elif c.region is not None:
            ent_type.append(2); ent_idx.append(c.region)
        else:
            ent_type.append(0); ent_idx.append(0)
        if c.exec_type == "uav":
            ex_type.append(1); ex_idx.append(uids.index(c.exec_id))
        elif c.exec_type == "team":
            ex_type.append(2); ex_idx.append(gids.index(c.exec_id))
        else:
            ex_type.append(0); ex_idx.append(0)
        f = c.feats
        pair.append([f[0] / 60.0, f[1] / 60.0, f[2] / 60.0, f[3], f[4], float(c.arrival)])

    return {"target": _t(tf, TARGET_DIM), "region": _t(rf, REGION_DIM),
            "uav": _t(uf, UAV_DIM), "team": _t(gf, TEAM_DIM), "global": _t(glob, GLOBAL_DIM),
            "kind": torch.tensor(kind, dtype=torch.long),
            "ent_type": torch.tensor(ent_type, dtype=torch.long),
            "ent_idx": torch.tensor(ent_idx, dtype=torch.long),
            "ex_type": torch.tensor(ex_type, dtype=torch.long),
            "ex_idx": torch.tensor(ex_idx, dtype=torch.long),
            "pair": _t(pair, PAIR_DIM)}
