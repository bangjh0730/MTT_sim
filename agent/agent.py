"""The agent at the BS: perception -> memory/world model -> reasoning -> action -> feedback.

  perception   EKF tracks (agent/tracker.py) and an event detector
  memory       the current plan, a decision log with predicted outcomes, the
               corrected motion model; across missions, the trained policy
  world model  agent/world_model.py, planned with the agent's own q
  reasoning    a builder (learned policy or baseline) composes the plan from the
               task schemas at each event (agent/task_model.py)
  action       dispatch of subtask queues and target points (agent/executor.py)
  feedback     motion-model correction from prediction errors (agent/reflection.py)
"""
import time

import numpy as np

from config.params import (DT, NIS_EVENT, PERIOD_SLOTS, TEAM_LATE_S, MIN_REPLAN_GAP, REWARD)
from agent.tracker import Tracker
from agent.reflection import MotionModelCorrector
from agent.world_model import RegionBelief, reacquire_time

DEADLINE_WARN = 10.0     # s
from agent.task_model import BuildState, Snapshot, Plan
from agent.executor import dispatch


def reward_of(u):
    """Training reward of one rescue with survival utility u (config REWARD)."""
    if REWARD == "rescue":
        return 1.0
    if REWARD == "rescue+utility":
        return 1.0 + u
    return u


class Agent:
    def __init__(self, builder, q_mode="full", event_mode="event", fixed_chain=False):
        self.builder = builder
        self.q_mode = q_mode
        self.event_mode = event_mode          # "event" or "periodic"
        self.fixed_chain = fixed_chain
        self.recorder = None                  # training rollout, set by the trainer

    # ------------------------------------------------------------------
    def reset(self, env, q_true):
        self.corrector = MotionModelCorrector(self.q_mode, q_true)
        self.tracker = Tracker(self.corrector.q_filter)
        self.belief = RegionBelief(env.map_size)
        self.plan = Plan()
        self.uav_ids, self.team_ids = sorted(env.uavs), sorted(env.teams)
        self.last_cmd = {}
        self.last_replan = -10 ** 9
        self.idle_prev = set()
        self.n_events = 0
        self.event_counts = {}
        self.decision_times = []
        self.chain_log = []                   # (t, k, chain type, team wait s)
        self.decision_log = []                # (t, k, predicted arrival) for rescues

    # ------------------------------------------------------------------
    def step(self, obs) -> dict:
        t = obs["t"]
        now = t * DT
        if t > 0:
            self.tracker.predict_all()
        new, nis = self.tracker.ingest(obs)
        self.corrector.observe(nis, t)
        self.tracker.q = self.corrector.q_filter

        wide = [obs["uav_pos"][i] for i in self.uav_ids
                if self.last_cmd.get("uav", {}).get(i, {}).get("measure") is None]
        self.belief.step(wide)

        events = []
        if t == 0:
            events.append("start")
        events += ["detection"] * len(new)

        if self.recorder is not None:
            self.recorder.pending += sum(reward_of(u) for _, _, u in obs["rescued"])
        for k, _, _ in obs["rescued"]:
            self._drop_target(k); events.append("rescue")
        for k in obs["lost"]:
            self._drop_target(k); events.append("loss")

        measured = {k for _, k, *_ in obs["measurements"]} | {k for _, k, *_ in obs["detections"]}
        for i, k, why in obs["misses"]:
            for c in self.plan.uav_timeline(i):
                if c.target == k and c.start <= now <= c.end:
                    c.missed = True
            if why == "beam":
                events.append("miss")
        for c in self.plan.live():
            if c.kind == "track" and not c.arrival and c.target in measured and c.start <= now <= c.end:
                c.done = True        # a non-arrival track ends once the target is measured
            elif c.kind in ("track", "scan") and now > c.end:
                c.done = True
                if c.kind == "scan":
                    events.append("uav_idle")
            elif c.kind == "rescue" and c.started and not c.late_flagged and now > c.eta + TEAM_LATE_S:
                c.late_flagged = True
                events.append("team_late")
        if any(v > NIS_EVENT for _, v in nis):
            events.append("prediction_error")
        # predicted loss of re-acquirability of a target with no measurement planned in time
        for k, tr in self.tracker.tracks.items():
            dl = now + reacquire_time(tr.Sigma, self.corrector.q_model)
            if dl - now < DEADLINE_WARN and not any(
                    c.kind == "track" and c.start <= dl for c in self.plan.of_target(k)):
                events.append("track_deadline")
                break
        idle_now = {i for i in self.uav_ids
                    if not self.plan.uav_timeline(i)
                    and not ((sc := self.plan.scan_of(i)) is not None and sc.start <= now <= sc.end)}
        if idle_now - self.idle_prev:
            events.append("uav_idle")          # a UAV has just run out of subtasks
        self.idle_prev = idle_now

        if self.event_mode == "periodic":
            events = ["start"] if t == 0 else (["periodic"] if t - self.last_replan >= PERIOD_SLOTS else [])
        else:
            if t - self.last_replan >= PERIOD_SLOTS:
                events.append("periodic")
            # Soft events are acted on at most every MIN_REPLAN_GAP slots; detections,
            # rescues, losses, misses and late teams trigger planning immediately.
            soft = {"prediction_error", "periodic", "track_deadline"}
            if all(e in soft for e in events) and t - self.last_replan < MIN_REPLAN_GAP:
                events = []

        if events:
            self.replan(obs, now, events)
        self.last_cmd = dispatch(self.plan, self.tracker.tracks, self.belief,
                                 obs["uav_pos"], obs["team_pos"], now)
        return self.last_cmd

    # ------------------------------------------------------------------
    def _drop_target(self, k):
        self.tracker.drop(k)
        for c in self.plan.live():
            if c.target == k:
                c.done = True

    def replan(self, obs, now, events):
        self.n_events += 1
        for e in set(events):
            self.event_counts[e] = self.event_counts.get(e, 0) + 1
        self.last_replan = obs["t"]
        # The whole plan is rebuilt at every event, subtasks under way included: the
        # latest plan always takes priority. Only the fact that a UAV's last
        # narrow-beam attempt on a target missed is carried over, so the executor
        # still re-acquires with the wide beam.
        missed = {(c.exec_id, c.target) for c in self.plan.live() if c.kind == "track" and c.missed}
        kept = []
        snap = Snapshot(now=now, tracks=self.tracker.tracks, q_model=self.corrector.q_model,
                        belief=self.belief, uav_pos=dict(obs["uav_pos"]),
                        team_pos=dict(obs["team_pos"]))
        state = BuildState(snap, kept, fixed_chain=self.fixed_chain)
        t0 = time.perf_counter()
        self.plan = self.builder.build(state, self)
        self.decision_times.append(time.perf_counter() - t0)
        for c in self.plan.live():
            if c.kind == "track" and (c.exec_id, c.target) in missed:
                c.missed = True
        self._log_chains(state, now)

    def _log_chains(self, state, now):
        for k in self.tracker.tracks:
            subs = self.plan.of_target(k)
            kinds = [s.kind for s in subs]
            if "rescue" in kinds:
                extra = any(s.kind == "track" and not s.arrival for s in subs)
                ch = "rescue+arrival track+earlier tracks" if extra else "rescue+arrival track"
                r = [s for s in subs if s.kind == "rescue"][0]
                if not r.started:
                    self.decision_log.append((now, k, r.eta))
            elif "track" in kinds:
                ch = "deferred (tracked)"
            else:
                ch = "deferred"
            wait = min(state.team_free(g)[0] for g in self.team_ids) - now
            self.chain_log.append((now, k, ch, wait))
