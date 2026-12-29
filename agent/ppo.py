"""PPO for the building policy, with missions collected in parallel workers.

One transition per building step. Steps inside one event have no elapsed time
between them; the survival utility collected until the next event is credited to
the last step of the event, and returns are discounted by gamma ** (elapsed s).
"""
import csv
import multiprocessing as mp
import os
import time

import numpy as np
import torch

from config.params import (PPO_LR, PPO_GAMMA, PPO_LAMBDA, PPO_CLIP, PPO_EPOCHS,
                           PPO_ENT_COEF, PPO_VF_COEF, PPO_MAX_GRAD, PPO_MINIBATCH,
                           Q_TRUE_RANGE, T_SLOTS_TRAIN, TRAIN_EPISODES, NUM_WORKERS,
                           MISSIONS_PER_UPDATE, SAVE_EVERY, P_BIRTH_RANGE, SHAPING_C,
                           REPLAN_GATE, RL_EVENT_MODE)
from agent.policy import BuilderPolicy
from agent.builders import RLBuilder
from agent.agent import Agent
from agent.runner import run_mission


class Rollout:
    """Training transitions of one mission. `phi` is the number of detected, unrescued
    targets at the step; the shaping term gamma**dt * C*phi' - C*phi is added to each
    transition (potential 0 at the end of the mission)."""

    def __init__(self):
        self.steps, self.pending = [], 0.0

    def add(self, obs, a, logp, v, now, phi=0):
        if self.steps:
            prev = self.steps[-1]
            prev["dt"] = now - prev["time"]
            prev["reward"] += self.pending + SHAPING_C * (PPO_GAMMA ** prev["dt"] * phi - prev["phi"])
        self.pending = 0.0
        self.steps.append({"obs": obs, "a": a, "logp": logp, "v": v, "time": now, "phi": phi,
                           "reward": 0.0, "dt": 0.0, "done": False})

    def close(self):
        if self.steps:
            last = self.steps[-1]
            last["reward"] += self.pending - SHAPING_C * last["phi"]
            last["done"] = True
        self.pending = 0.0


def gae(steps):
    adv, last = np.zeros(len(steps)), 0.0
    for j in reversed(range(len(steps))):
        s = steps[j]
        disc = 0.0 if s["done"] else PPO_GAMMA ** s["dt"]
        v_next = 0.0 if s["done"] else steps[j + 1]["v"]
        delta = s["reward"] + disc * v_next - s["v"]
        last = delta + disc * PPO_LAMBDA * last
        adv[j] = last
    ret = adv + np.array([s["v"] for s in steps])
    return adv, ret


def ppo_update(policy, opt, rollouts):
    """rollouts: list of per-mission step lists. Advantages are computed per mission
    (each ends with done=True), then all steps are pooled for minibatch updates."""
    steps, adv, ret = [], [], []
    for r in rollouts:
        if not r:
            continue
        a, g = gae(r)
        steps += r
        adv.append(a)
        ret.append(g)
    if not steps:
        return {}
    adv, ret = np.concatenate(adv), np.concatenate(ret)
    adv_n = (adv - adv.mean()) / (adv.std() + 1e-8)
    old_logp = torch.tensor([s["logp"] for s in steps])
    acts = torch.tensor([s["a"] for s in steps])
    adv_t, ret_t = torch.tensor(adv_n, dtype=torch.float32), torch.tensor(ret, dtype=torch.float32)
    idx = np.arange(len(steps))
    stats = {"pl": 0.0, "vl": 0.0, "ent": 0.0, "n": 0}
    for _ in range(PPO_EPOCHS):
        np.random.shuffle(idx)
        for b in range(0, len(idx), PPO_MINIBATCH):
            mb = idx[b:b + PPO_MINIBATCH]
            logits, cmask, v = policy.forward_batch([steps[j]["obs"] for j in mb])
            dist = torch.distributions.Categorical(logits=logits)
            logp = dist.log_prob(acts[mb])
            ratio = torch.exp(logp - old_logp[mb])
            a = adv_t[mb]
            pl = -torch.min(ratio * a, torch.clamp(ratio, 1 - PPO_CLIP, 1 + PPO_CLIP) * a).mean()
            vl = ((v - ret_t[mb]) ** 2).mean()
            ent = dist.entropy().mean()
            loss = pl + PPO_VF_COEF * vl - PPO_ENT_COEF * ent
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), PPO_MAX_GRAD)
            opt.step()
            stats["pl"] += pl.item(); stats["vl"] += vl.item(); stats["ent"] += ent.item(); stats["n"] += 1
    n = max(stats.pop("n"), 1)
    return {k: v / n for k, v in stats.items()}


# ---------------------------------------------------------------------- workers
def _worker_init():
    torch.set_num_threads(1)


def collect_mission(state_dict, seed, q_true, q_mode, fixed_chain, event_mode, p_birth=None):
    """Runs one training mission with the given policy weights (in a worker).

    Weights come in and observations go out as NumPy arrays, not torch tensors:
    torch passes tensors between processes through shared-memory file handles, one
    per tensor, and thousands of small observation tensors per mission exhaust them
    ("unable to mmap ... Cannot allocate memory")."""
    from envs.MTTEnv import MTTEnv
    policy = BuilderPolicy()
    policy.load_state_dict({k: torch.from_numpy(v) for k, v in state_dict.items()})
    policy.eval()
    agent = Agent(RLBuilder(policy, greedy=False), q_mode=q_mode,
                  event_mode=event_mode, fixed_chain=fixed_chain,
                  replan_gate=REPLAN_GATE and not fixed_chain)
    agent.recorder = Rollout()
    m = run_mission(MTTEnv(t_slots=T_SLOTS_TRAIN), agent, seed=seed, q_true=q_true,
                    T=T_SLOTS_TRAIN, p_birth=p_birth)
    agent.recorder.close()
    for st in agent.recorder.steps:
        st["obs"] = {k: v.numpy() for k, v in st["obs"].items()}
    return agent.recorder.steps, m


def _to_torch(rollouts):
    for r in rollouts:
        for st in r:
            st["obs"] = {k: torch.from_numpy(v) for k, v in st["obs"].items()}
    return rollouts


def train(save_path, episodes=TRAIN_EPISODES, workers=NUM_WORKERS,
          missions_per_update=MISSIONS_PER_UPDATE, seed=0, q_mode="full",
          fixed_chain=False, event_mode=None):
    """PPO training. Each update collects `missions_per_update` missions in parallel
    with the current policy (true q drawn per mission), then updates the policy."""
    if event_mode is None:
        event_mode = "event" if fixed_chain else RL_EVENT_MODE
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    policy = BuilderPolicy()
    opt = torch.optim.Adam(policy.parameters(), lr=PPO_LR)
    os.makedirs(save_path, exist_ok=True)
    tag = "fixed_chain" if fixed_chain else "policy"
    log_path = os.path.join(save_path, f"{tag}_train_log.csv")
    lo, hi = np.log(Q_TRUE_RANGE[0]), np.log(Q_TRUE_RANGE[1])

    pool = mp.get_context("spawn").Pool(workers, initializer=_worker_init) if workers > 1 else None
    done, upd, t_start, next_save = 0, 0, time.time(), SAVE_EVERY
    pb_lo, pb_hi = P_BIRTH_RANGE
    with open(log_path, "w", newline="") as f:
        log = csv.writer(f)
        log.writerow(["missions", "mean_utility", "mean_rescued", "mean_born", "mean_lost",
                      "steps", "policy_loss", "value_loss", "entropy", "elapsed_s", "mean_p_birth",
                      "keep_frac"])
        try:
            while done < episodes:
                n = min(missions_per_update, episodes - done)
                sd = {k: v.detach().cpu().numpy().copy() for k, v in policy.state_dict().items()}
                args = [(sd, int(rng.integers(1 << 30)), float(np.exp(rng.uniform(lo, hi))),
                         q_mode, fixed_chain, event_mode, float(rng.uniform(pb_lo, pb_hi)))
                        for _ in range(n)]
                results = pool.starmap(collect_mission, args) if pool else [collect_mission(*a) for a in args]
                rollouts = _to_torch([r for r, _ in results])
                ms = [m for _, m in results]
                policy.train()
                st = ppo_update(policy, opt, rollouts)
                done += n
                upd += 1
                row = [done, np.mean([m["total_utility"] for m in ms]),
                       np.mean([m["n_rescued"] for m in ms]), np.mean([m["n_born"] for m in ms]),
                       np.mean([m["n_lost"] for m in ms]), sum(len(r) for r in rollouts),
                       st.get("pl", 0.0), st.get("vl", 0.0), st.get("ent", 0.0),
                       time.time() - t_start, np.mean([a[-1] for a in args]),
                       np.mean([m["n_kept"] / max(m["n_events"], 1) for m in ms])]
                log.writerow(row)
                f.flush()
                print(f"[train {done:6d}/{episodes}] utility={row[1]:.2f}  rescued={row[2]:.1f}/{row[3]:.1f}  "
                      f"lost={row[4]:.1f}  p_b={row[10]:.3f}  kept={100 * row[11]:.0f}%  steps={row[5]}  ent={row[8]:.2f}  "
                      f"elapsed={row[9] / 60:.1f} min  ETA={row[9] / done * (episodes - done) / 3600:.1f}h",
                      flush=True)
                if done >= next_save or done >= episodes:
                    torch.save(policy.state_dict(), os.path.join(save_path, f"{tag}.pt"))
                    torch.save(policy.state_dict(), os.path.join(save_path, f"{tag}_{done}.pt"))
                    next_save += SAVE_EVERY
        finally:
            if pool:
                pool.close()
                pool.join()
    return policy
