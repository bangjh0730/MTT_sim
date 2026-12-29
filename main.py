"""Agentic multi-UAV search and rescue.

  python main.py --mode train [--episodes 10000] [--workers 8] [--missions_per_update 8] [--fixed_chain]
  python main.py --mode eval  --builder rl|heuristic|grstaps|tase|reimer|bgdts
                 [--q_mode fixed|filter|full|oracle] [--event_mode self|event|periodic]
                 [--seeds 10] [--q_true 0.05] [--p_birth 0.015]
"""
import argparse
import json
import os

import numpy as np

import config.params as P


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["train", "eval"], default="train")
    ap.add_argument("--builder", choices=["rl", "heuristic", "grstaps", "tase", "reimer", "bgdts"],
                    default="rl", help="proposed agent (rl) or a baseline; see agent/factory.py")
    ap.add_argument("--fixed_chain", action="store_true",
                    help="train: fixed subtask chains (the TASE baseline, evaluated with --builder tase)")
    ap.add_argument("--q_mode", choices=["fixed", "filter", "full", "oracle"], default="full")
    ap.add_argument("--event_mode", choices=["self", "event", "periodic"], default=None,
                    help="when the agent replans (default: config RL_EVENT_MODE for rl, event for baselines)")
    ap.add_argument("--episodes", type=int, default=P.TRAIN_EPISODES, help="train: number of missions")
    ap.add_argument("--workers", type=int, default=P.NUM_WORKERS, help="train: parallel processes")
    ap.add_argument("--missions_per_update", type=int, default=P.MISSIONS_PER_UPDATE,
                    help="train: missions collected per PPO update")
    ap.add_argument("--seeds", type=int, default=10, help="eval: number of missions")
    ap.add_argument("--seed0", type=int, default=1000, help="eval: first seed (held out from training)")
    ap.add_argument("--q_true", type=float, default=P.Q_TRUE)
    ap.add_argument("--p_birth", type=float, default=P.P_BIRTH, help="eval: target birth probability per slot")
    ap.add_argument("--save", default="./results")
    args = ap.parse_args()

    from envs.MTTEnv import MTTEnv
    print(f"[Config] map={P.MAP_SIZE:.0f} m  uavs={P.NUM_UAVS}  teams={P.NUM_TEAMS}  "
          f"p_b={P.P_BIRTH} (train {P.P_BIRTH_RANGE[0]}-{P.P_BIRTH_RANGE[1]})  gamma={P.PPO_GAMMA}  q_true={P.Q_TRUE}  q_prior={P.Q_PRIOR}  v_target={P.V_MAX_TARGET * 3.6:.0f} km/h  "
          f"reward={P.REWARD}  T_surv={P.T_SURV}  rl_replanning={P.RL_EVENT_MODE} {P.CHECK_DELAYS}")

    if args.mode == "train":
        from agent.ppo import train
        train(args.save, episodes=args.episodes, workers=args.workers,
              missions_per_update=args.missions_per_update, q_mode=args.q_mode,
              fixed_chain=args.fixed_chain, event_mode=args.event_mode)
        return

    from agent.factory import make_agent
    from agent.runner import run_mission

    agent = make_agent(args.builder, args.save, q_mode=args.q_mode, event_mode=args.event_mode)
    env = MTTEnv(t_slots=P.T_SLOTS)

    runs = []
    for s in range(args.seed0, args.seed0 + args.seeds):
        m = run_mission(env, agent, seed=s, q_true=args.q_true, p_birth=args.p_birth)
        runs.append(m)
        print(f"[seed {s}] utility={m['total_utility']:.2f}  rescued={m['n_rescued']}/{m['n_born']}  "
              f"lost={m['n_lost']}  det_delay={m['mean_detection_delay']:.0f}s  "
              f"rescue_delay={m['mean_rescue_delay']:.0f}s  events={m['n_events']} (kept {m['n_kept']})  "
              f"q_hat={m['q_final']:.3f}  chains={m['chains']}")

    keys = ["total_utility", "n_rescued", "n_lost", "n_born", "mean_detection_delay",
            "mean_rescue_delay", "n_events", "mean_decision_ms", "q_final"]
    summary = {k: float(np.nanmean([r[k] for r in runs])) for k in keys}
    print("[Mean] " + "  ".join(f"{k}={v:.3f}" for k, v in summary.items()))
    os.makedirs(args.save, exist_ok=True)
    name = f"eval_{args.builder}_{args.q_mode}_{agent.event_mode}_pb{args.p_birth}.json"
    with open(os.path.join(args.save, name), "w") as f:
        json.dump({"summary": summary, "runs": runs}, f, indent=1, default=float)


if __name__ == "__main__":
    main()
