"""Diagnostics of tracking and coordination quality (evaluation only).

Uses the ground truth of the simulator, which the agent never sees.

Tracking (every slot, every detected target still alive)
  est_err              distance between the agent's estimate and the true position
  in_beam_frac         share of target-slots whose estimate error is within the beam
                       footprint, i.e. the target would be hit by a measurement aimed
                       at its estimate
  lost_track           a tracked target whose error grows past the footprint
  measurement_hit_rate narrow-beam measurements that hit / attempted

Coordination (per rescued target)
  wait_dispatch   detection -> a team is first sent to the target
  drive           dispatch  -> the team reaches the estimate it was driving to
  final_search    reaching the estimate -> rescue (time lost because the estimate was off)
  arrival_error   distance from the team to the true target when it reaches the estimate
  tracked_at_arrival  a UAV measured the target within the 10 s before the team arrived
"""
import numpy as np

from config.params import DT, R_G
from agent.world_model import FOOTPRINT

ARRIVE_TOL = 2.0     # m, the team "reaches the estimate" within this distance of its goal


class Diagnostics:
    def __init__(self):
        self.err, self.in_beam = [], []
        self.attempts = self.hits = 0
        self.miss_reason = {}
        self.lost_track = 0
        self._was_in = {}
        self.dispatch, self.arrive, self.arr_err, self.last_meas = {}, {}, {}, {}
        self.rescues = []          # dicts per rescued target
        self.detected_lost = 0

    def step(self, env, agent, cmds, obs):
        t = obs["t"]
        for _, k, *_ in obs["measurements"]:
            self.last_meas[k] = t
        for _, k, *_ in obs["detections"]:
            self.last_meas.setdefault(k, None)
        self.attempts += sum(1 for c in cmds.get("uav", {}).values() if c.get("measure") is not None)
        self.hits += len(obs["measurements"])
        for _, _, why in obs["misses"]:
            self.miss_reason[why] = self.miss_reason.get(why, 0) + 1

        for k, tr in agent.tracker.tracks.items():
            if k not in env.targets:
                continue
            e = float(np.linalg.norm(tr.mu[:2] - env.targets[k].pos))
            inside = e <= FOOTPRINT
            self.err.append(e)
            self.in_beam.append(inside)
            if self._was_in.get(k, True) and not inside:
                self.lost_track += 1
            self._was_in[k] = inside

        for g, c in cmds.get("team", {}).items():
            k = c.get("serving")
            if k is None or k not in env.targets:
                continue
            self.dispatch.setdefault(k, t)
            if k not in self.arrive and c.get("goal") is not None and \
                    np.linalg.norm(env.teams[g].pos - np.asarray(c["goal"])) <= ARRIVE_TOL:
                self.arrive[k] = t
                self.arr_err[k] = float(np.linalg.norm(env.teams[g].pos - env.targets[k].pos))

        for k, g, u in obs["rescued"]:
            rec = [r for r in env.rescued_log if r[0] == k][-1]
            det = rec[3]
            arr = self.arrive.get(k, t)          # rescued on the way: arrival = rescue
            lm = self.last_meas.get(k)
            self.rescues.append({
                "wait_dispatch": (self.dispatch.get(k, t) - det) * DT if det is not None else np.nan,
                "drive": (arr - self.dispatch.get(k, t)) * DT,
                "final_search": (t - arr) * DT,
                "arrival_error": self.arr_err.get(k, 0.0),
                "tracked_at_arrival": lm is not None and arr - lm <= 10.0 / DT,
            })
        for k in obs["lost"]:
            if any(r[0] == k and r[2] is not None for r in env.lost_log):
                self.detected_lost += 1

    def summary(self):
        r = self.rescues
        f = lambda key: float(np.nanmean([x[key] for x in r])) if r else float("nan")
        return {"est_err_mean": float(np.mean(self.err)) if self.err else float("nan"),
                "est_err_median": float(np.median(self.err)) if self.err else float("nan"),
                "in_beam_frac": float(np.mean(self.in_beam)) if self.in_beam else float("nan"),
                "lost_track": self.lost_track,
                "measurement_hit_rate": self.hits / max(self.attempts, 1),
                "misses": dict(self.miss_reason),
                "wait_dispatch_s": f("wait_dispatch"), "drive_s": f("drive"),
                "final_search_s": f("final_search"), "arrival_error_m": f("arrival_error"),
                "tracked_at_arrival_frac": f("tracked_at_arrival"),
                "detected_then_lost": self.detected_lost}
