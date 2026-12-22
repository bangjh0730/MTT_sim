"""Rescue and loss. A target is rescued when the team serving it is within R_G of
its TRUE position, and lost once it has waited longer than T_SURV."""
import numpy as np
from config.params import R_G, T_SURV


def apply_rescues(env) -> list:
    out = []
    for g in sorted(env.teams):
        k = env.teams[g].serving
        if k is None or k not in env.targets:
            continue
        if np.linalg.norm(env.teams[g].pos - env.targets[k].pos) <= R_G:
            out.append((k, g, env.targets[k].utility(env.t)))
    return out


def apply_expiry(env) -> list:
    return [k for k in sorted(env.targets) if env.targets[k].age_s(env.t) > T_SURV]
