"""Dispatch: turns the current plan into per-slot commands for the UAVs and teams.

The executors make no decisions. A UAV measures the target of its active
track subtask with the narrow beam, falling back to the wide beam for one
slot after a miss so it can re-acquire; otherwise it flies to its next subtask or
sweeps its scan region with the wide beam. A team drives toward the latest
estimate of the target at the head of its queue.
"""
import numpy as np

from config.params import DT, STANDOFF
from envs.ISAC import R_TRACK_HORIZ
from agent.world_model import uav_travel


def standoff_point(est, pos):
    d = pos - est
    n = float(np.linalg.norm(d))
    u = d / n if n > 1e-6 else np.array([1.0, 0.0])
    return est + STANDOFF * u


def uav_command(i, plan, tracks, belief, uav_pos, now):
    pos = uav_pos[i]
    tl = plan.uav_timeline(i)
    active = [c for c in tl if c.start <= now <= c.end and c.target in tracks]
    if active:
        c = active[0]
        c.started = True
        est = tracks[c.target].pos
        close = np.linalg.norm(est - pos) <= R_TRACK_HORIZ
        if close and not c.missed:
            return {"waypoint": standoff_point(est, pos), "measure": c.target, "aim": est}
        c.missed = False
        return {"waypoint": standoff_point(est, pos), "measure": None}
    upcoming = [c for c in tl if c.start > now and c.target in tracks]
    if upcoming:
        c = upcoming[0]
        est = tracks[c.target].pos
        if now + uav_travel(pos, est) >= c.start - 2.0:
            return {"waypoint": est, "measure": None}
    sc = plan.scan_of(i)
    if sc is not None and sc.start <= now <= sc.end:
        sc.started = True
        return {"waypoint": belief.best_cell_in_region(sc.region, pos), "measure": None}
    return {"waypoint": None, "measure": None}


def team_command(g, plan, tracks):
    q = [r for r in plan.team_queue(g) if r.target in tracks]
    if not q:
        return {"serving": None, "goal": None}
    r = q[0]
    r.started = True
    return {"serving": r.target, "goal": tracks[r.target].pos}


def dispatch(plan, tracks, belief, uav_pos, team_pos, now):
    return {"uav": {i: uav_command(i, plan, tracks, belief, uav_pos, now) for i in uav_pos},
            "team": {g: team_command(g, plan, tracks) for g in team_pos}}
