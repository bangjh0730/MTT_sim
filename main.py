"""Agentic multi-UAV search and rescue.

  python main.py --mode train [--episodes 10000] [--workers 8] [--missions_per_update 8] [--fixed_chain]
  python main.py --mode eval  --builder rl|heuristic [--fixed_chain]
                 [--q_mode fixed|filter|full|oracle] [--event_mode event|periodic]
                 [--seeds 10] [--q_true 0.05]
"""
import argparse
import json
import os

import numpy as np

import config.params as P


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["train", "eval"], default="train")
    ap.add_argument("--builder", choices=["rl", "heuristic"], default="rl")
    ap.add_argument("--fixed_chain", action="store_true",
                    help="ablation: every target gets a rescue and the full chain; tracks mandatory")
    ap.add_argument("--q_mode", choices=["fixed", "filter", "full", "oracle"], default="full")
    ap.add_argument("--event_mode", choices=["event", "periodic"], default="event")
    ap.add_argument("--episodes", type=int, default=P.TRAIN_EPISODES, help="train: number of missions")
    ap.add_argument("--workers", type=int, default=P.NUM_WORKERS, help="train: parallel processes")
    ap.add_argument("--missions_per_update", type=int, default=P.MISSIONS_PER_UPDATE,
                    help="train: missions collected per PPO update")
    ap.add_argument("--seeds", type=int, default=10, help="eval: number of missions")
    ap.add_argument("--seed0", type=int, default=1000, help="eval: first seed (held out from training)")
    ap.add_argument("--q_true", type=float, default=P.Q_TRUE)
    ap.add_argument("--save", default="./results")
    args = ap.parse_args()

    from envs.MTTEnv import MTTEnv
    print(f"[Config] map={P.MAP_SIZE:.0f} m  uavs={P.NUM_UAVS}  teams={P.NUM_TEAMS}  "
          f"p_b={P.P_BIRTH}  q_prior={P.Q_PRIOR}  xi={P.XI}  T_surv={P.T_SURV}")

    if args.mode == "train":
        from agent.ppo import train
        train(args.save, episodes=args.episodes, workers=args.workers,
              missions_per_update=args.missions_per_update, q_mode=args.q_mode,
              fixed_chain=args.fixed_chain, event_mode=args.event_mode)
        return

    import torch
    from agent.agent import Agent
    from agent.builders import RLBuilder, HeuristicBuilder
    from agent.policy import BuilderPolicy
    from agent.runner import run_mission

    if args.builder == "rl":
        policy = BuilderPolicy()
        tag = "fixed_chain" if args.fixed_chain else "policy"
        policy.load_state_dict(torch.load(os.path.join(args.save, f"{tag}.pt")))
        policy.eval()
        builder = RLBuilder(policy, greedy=True)
    else:
        builder = HeuristicBuilder()
    agent = Agent(builder, q_mode=args.q_mode, event_mode=args.event_mode,
                  fixed_chain=args.fixed_chain)
    env = MTTEnv(t_slots=P.T_SLOTS)

    runs = []
    for s in range(args.seed0, args.seed0 + args.seeds):
        m = run_mission(env, agent, seed=s, q_true=args.q_true)
        runs.append(m)
        print(f"[seed {s}] utility={m['total_utility']:.2f}  rescued={m['n_rescued']}/{m['n_born']}  "
              f"lost={m['n_lost']}  det_delay={m['mean_detection_delay']:.0f}s  "
              f"rescue_delay={m['mean_rescue_delay']:.0f}s  events={m['n_events']}  "
              f"q_hat={m['q_final']:.3f}  chains={m['chains']}")

    keys = ["total_utility", "n_rescued", "n_lost", "n_born", "mean_detection_delay",
            "mean_rescue_delay", "n_events", "mean_decision_ms", "q_final"]
    summary = {k: float(np.nanmean([r[k] for r in runs])) for k in keys}
    print("[Mean] " + "  ".join(f"{k}={v:.3f}" for k, v in summary.items()))
    os.makedirs(args.save, exist_ok=True)
    name = f"eval_{args.builder}{'_fixedchain' if args.fixed_chain else ''}_{args.q_mode}_{args.event_mode}.json"
    with open(os.path.join(args.save, name), "w") as f:
        json.dump({"summary": summary, "runs": runs}, f, indent=1, default=float)


if __name__ == "__main__":
    main()
