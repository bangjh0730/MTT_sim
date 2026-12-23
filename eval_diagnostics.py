"""Tracking and coordination diagnostics for a builder.

  python eval_diagnostics.py --builder rl --seeds 20 --q_true 0.05
  python eval_diagnostics.py --builder reimer --seeds 20     (also heuristic, grstaps, tase, bgdts)
"""
import argparse
import os

import numpy as np

import config.params as P
from envs.MTTEnv import MTTEnv
from agent.factory import make_agent, BUILDERS
from agent.runner import run_mission


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--builder", choices=BUILDERS, default="rl")
    ap.add_argument("--checkpoint", default=None, help="rl/tase: weights file in --save")
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--seed0", type=int, default=1000)
    ap.add_argument("--q_true", type=float, default=P.Q_TRUE)
    ap.add_argument("--save", default="./results")
    a = ap.parse_args()

    D, M = [], []
    for s in range(a.seed0, a.seed0 + a.seeds):
        agent = make_agent(a.builder, a.save, checkpoint=a.checkpoint)
        m = run_mission(MTTEnv(t_slots=P.T_SLOTS), agent, seed=s, q_true=a.q_true,
                        diagnostics=True)
        M.append(m)
        D.append(m["diagnostics"])
    g = lambda k: float(np.nanmean([d[k] for d in D]))
    print(f"[{a.builder}] utility={np.mean([m['total_utility'] for m in M]):.2f}  "
          f"rescued={np.mean([m['n_rescued'] for m in M]):.1f}/{np.mean([m['n_born'] for m in M]):.1f}")
    print(f"  tracking:     estimate error mean={g('est_err_mean'):.1f} m  median={g('est_err_median'):.1f} m  "
          f"within beam={g('in_beam_frac'):.3f}  lost tracks/mission={g('lost_track'):.1f}  "
          f"measurement hit rate={g('measurement_hit_rate'):.3f}")
    print(f"  coordination: detection->dispatch={g('wait_dispatch_s'):.1f} s  drive={g('drive_s'):.1f} s  "
          f"final search={g('final_search_s'):.1f} s  arrival error={g('arrival_error_m'):.1f} m  "
          f"tracked at arrival={g('tracked_at_arrival_frac'):.2f}  detected-then-lost/mission={g('detected_then_lost'):.1f}")


if __name__ == "__main__":
    main()
