"""Task model (after GRSTAPS): capabilities as task schemas with preconditions and
effects, and the plan as a set of subtasks with executors, times and precedence.

Schemas (the search-tracking-rescue capabilities of Li et al., IEEE TVT 2026)
  scan(R, uav)           the UAV searches region R         -> targets in R are detected
  track(k, uav, window)  the UAV measures k in the window  -> k's estimate stays accurate
  rescue(k, team)        the team drives to k              -> k is rescued
                         precondition: k is tracked during the team's arrival

A rescue therefore opens the condition "k tracked at the team's arrival", which the
agent satisfies with an arrival track (a track whose window covers the arrival).
Further tracks may be needed before it so that k stays inside the beam until then.
A non-arrival track ends once k has been measured; an arrival track measures k
until the window ends or k is rescued.

A target for which no rescue is created at an event is simply deferred; the agent
may create its rescue at a later event.

The agent does not receive subtasks. At each event it builds the plan step by step
(BuildState below); which subtasks exist, for which targets and executors, is the
agent's choice. Times are not chosen by the agent: they follow from precedence and
travel times (the scheduling rules in this file).
"""
import itertools
from dataclasses import dataclass, field

import numpy as np

from config.params import (DT, T_SURV, ARRIVAL_LEAD, TRACK_MARGIN, TRACK_WINDOW,
                           SCAN_HORIZON, MAX_BUILD_STEPS, SCAN_TOP_K)
from agent.world_model import (reacquire_time, propagate_cov, post_measurement_cov,
                               uav_travel, team_travel, survival_utility)

KINDS = ("rescue", "track", "scan", "finish", "keep", "replan", "wait")
# Trigger types the agent observes (multi-hot in the global features).
EVENT_TYPES = ("detection", "rescue", "loss", "miss", "team_late", "uav_idle",
               "prediction_error", "track_deadline", "periodic")
ARRIVAL_TAIL = 30.0       # s an arrival track may continue after the predicted arrival
TRACK_HORIZON = 120.0     # s, tracks are only planned this far ahead
MAX_TEAM_QUEUE = 2
_uid = itertools.count()


@dataclass
class Subtask:
    kind: str
    exec_type: str           # "uav" or "team"
    exec_id: int
    start: float             # s (mission time)
    end: float               # s
    target: int = None
    region: int = None
    eta: float = None        # rescue: predicted arrival time of the team
    started: bool = False
    done: bool = False
    missed: bool = False     # last narrow-beam attempt missed (executor falls back to wide beam)
    late_flagged: bool = False
    arrival: bool = False    # track whose window covers a team's arrival at the target
    uid: int = field(default_factory=lambda: next(_uid))


class Plan:
    def __init__(self, subtasks=None):
        self.subtasks = list(subtasks or [])

    def live(self):
        return [s for s in self.subtasks if not s.done]

    def uav_timeline(self, i, kinds=("track",)):
        return sorted([s for s in self.live() if s.exec_type == "uav" and s.exec_id == i
                       and s.kind in kinds], key=lambda s: s.start)

    def team_queue(self, g):
        return sorted([s for s in self.live() if s.kind == "rescue" and s.exec_id == g],
                      key=lambda s: s.start)

    def of_target(self, k, kind=None):
        return [s for s in self.live() if s.target == k and (kind is None or s.kind == kind)]

    def scan_of(self, i):
        sc = [s for s in self.live() if s.kind == "scan" and s.exec_id == i]
        return sc[0] if sc else None


@dataclass
class Snapshot:
    """What the agent knows when it plans."""
    now: float                 # s
    tracks: dict               # k -> Track (mu, Sigma, t_detect)
    q_model: float
    belief: object             # RegionBelief
    uav_pos: dict
    team_pos: dict


@dataclass
class Candidate:
    kind: str
    target: int = None
    region: int = None
    exec_type: str = None
    exec_id: int = None
    start: float = None
    end: float = None
    eta: float = None
    arrival: bool = False
    feats: tuple = (0.0, 0.0, 0.0, 0.0, 0.0)   # travel, start offset, lateness, slack, value


class BuildState:
    """MDP state of one planning episode (one event): the partial plan being built."""

    def __init__(self, snap: Snapshot, kept: list, fixed_chain: bool = False,
                 events=(), since_rebuild: float = 0.0, since_check: float = 0.0):
        self.s = snap
        if isinstance(events, dict):        # counts of what happened since the last check
            self.events = dict(events)
        else:
            self.events = {}
            for e in events:
                self.events[e] = self.events.get(e, 0) + 1
        self.since_rebuild = since_rebuild  # s since the plan was last rebuilt
        self.since_check = since_check      # s since the agent last looked at the state
        self.plan = Plan(kept)
        self.fixed_chain = fixed_chain
        self.steps = 0
        self.finished = False
        self._loc_cache = {}

    # ------------------------------------------------------------ helpers
    def t0(self, k):
        return self.s.tracks[k].t_detect * DT

    def est(self, k):
        return self.s.tracks[k].pos

    def loc(self, st):
        if st.target is not None and st.target in self.s.tracks:
            return self.est(st.target)
        if st.region is not None:
            return self.s.belief.region_centre(st.region)
        return None

    def arrival_track(self, k):
        a = [c for c in self.plan.of_target(k, "track") if c.arrival]
        return a[0] if a else None

    def open_arrivals(self):
        """Rescues whose precondition (an arrival track) is not yet satisfied."""
        return [r for r in self.plan.live() if r.kind == "rescue"
                and self.arrival_track(r.target) is None]

    def team_free(self, g):
        q = self.plan.team_queue(g)
        if not q:
            return self.s.now, self.s.team_pos[g]
        last = q[-1]
        return max(self.s.now, last.eta), self.est(last.target) if last.target in self.s.tracks else self.s.team_pos[g]

    def measurement_times(self, k):
        """Planned narrow-beam measurement times of k (middle of a track window,
        start of an arrival track)."""
        return sorted([s.start if s.arrival else s.start + (s.end - s.start) / 2
                       for s in self.plan.of_target(k, "track")])

    def next_deadline(self, k):
        """Time by which k must be measured again to stay re-acquirable, given the
        measurements already planned before its arrival track (if any)."""
        tr = self.s.tracks[k]
        t_last, Sig = self.s.now, tr.Sigma
        for tm in [t for t in self.measurement_times(k) if t >= self.s.now]:
            if t_last + reacquire_time(Sig, self.s.q_model) < tm:
                break            # deadline falls before this planned measurement
            Sig = post_measurement_cov(propagate_cov(Sig, tm - t_last, self.s.q_model))
            t_last = tm
        return t_last + reacquire_time(Sig, self.s.q_model)

    def arrival_start(self, k):
        a = self.arrival_track(k)
        return a.start if a is not None else None

    def fit_uav(self, i, desired_s, dur, loc, latest=None):
        """Earliest start >= desired_s at which UAV i can be at loc for dur seconds
        without breaking its other track commitments. None if not before latest."""
        tl = self.plan.uav_timeline(i)
        s = max(desired_s, self.s.now + uav_travel(self.s.uav_pos[i], loc))
        for _ in range(len(tl) + 2):
            clash = None
            for c in tl:
                cl = self.loc(c)
                if cl is None:
                    continue
                gap = uav_travel(loc, cl)
                if not (s + dur + gap <= c.start or s >= c.end + gap):
                    clash = c
                    s = c.end + gap
                    break
            if clash is None:
                break
        if latest is not None and s > latest:
            return None
        return s

    # ------------------------------------------------------------ candidates
    def candidates(self):
        s = self.s
        out = []
        open_a = self.open_arrivals()
        planned = {r.target for r in self.plan.live() if r.kind == "rescue"}
        detected = [k for k in sorted(s.tracks)]

        # rescue(k, team)
        for k in detected:
            if k in planned:
                continue
            for g in sorted(s.team_pos):
                if len(self.plan.team_queue(g)) >= MAX_TEAM_QUEUE:
                    continue
                tf, pf = self.team_free(g)
                eta = tf + team_travel(pf, self.est(k))
                age = eta - self.t0(k)
                if age > T_SURV:
                    continue
                out.append(Candidate("rescue", target=k, exec_type="team", exec_id=g,
                                     start=tf, end=eta, eta=eta,
                                     feats=(eta - s.now, tf - s.now, 0.0,
                                            (T_SURV - age) / T_SURV, survival_utility(age))))

        # arrival track(k, uav) for every rescue whose precondition is still open
        for r in open_a:
            k = r.target
            want = r.eta - ARRIVAL_LEAD
            for i in sorted(s.uav_pos):
                st = self.fit_uav(i, want, r.eta + ARRIVAL_TAIL - want, self.est(k))
                if st is None:
                    continue
                out.append(Candidate("track", target=k, exec_type="uav", exec_id=i, arrival=True,
                                     start=st, end=max(st, r.eta) + ARRIVAL_TAIL, eta=r.eta,
                                     feats=(uav_travel(s.uav_pos[i], self.est(k)), st - s.now,
                                            max(0.0, st - want),
                                            (T_SURV - (r.eta - self.t0(k))) / T_SURV,
                                            survival_utility(r.eta - self.t0(k)))))

        # track(k, uav): needed when k would stop being re-acquirable before its
        # arrival track.
        # Only the next measurement of each target is planned; later ones are planned
        # at later events.
        for k in detected:
            if any(c.start >= s.now and not c.arrival for c in self.plan.of_target(k, "track")):
                continue
            dl = self.next_deadline(k)
            gs = self.arrival_start(k)
            if (gs is not None and dl >= gs) or dl > s.now + TRACK_HORIZON:
                continue
            tm = max(s.now, dl - TRACK_MARGIN)
            for i in sorted(s.uav_pos):
                st = self.fit_uav(i, max(s.now, tm - TRACK_WINDOW), 2 * TRACK_WINDOW,
                                  self.est(k), latest=max(s.now, dl))
                if st is None:
                    continue
                out.append(Candidate("track", target=k, exec_type="uav", exec_id=i,
                                     start=st, end=st + 2 * TRACK_WINDOW,
                                     feats=(uav_travel(s.uav_pos[i], self.est(k)), st - s.now,
                                            max(0.0, dl - st), 0.0,
                                            survival_utility(s.now - self.t0(k)))))

        # scan(R, uav): the UAV sweeps R with the wide beam whenever it has no
        # track to execute, until the scan ends. Only the SCAN_TOP_K regions with the
        # most expected undetected targets that no other UAV is scanning are offered
        # (nearer first on ties).
        masses = [s.belief.region_mass(r) for r in range(s.belief.n_regions)]
        claimed = {c.region for c in self.plan.live() if c.kind == "scan"}
        free = [r for r in range(s.belief.n_regions) if r not in claimed]
        for i in sorted(s.uav_pos):
            if self.plan.scan_of(i) is not None:
                continue
            top = sorted(free,
                         key=lambda r: (-masses[r], uav_travel(s.uav_pos[i], s.belief.region_centre(r))))
            for r in top[:SCAN_TOP_K]:
                c = s.belief.region_centre(r)
                out.append(Candidate("scan", region=r, exec_type="uav", exec_id=i,
                                     start=s.now, end=s.now + SCAN_HORIZON,
                                     feats=(uav_travel(s.uav_pos[i], c), 0.0, 0.0, 0.0,
                                            masses[r])))

        if self.can_finish():
            out.append(Candidate("finish"))
        return out

    def can_finish(self):
        if self.open_arrivals():
            return False
        if self.fixed_chain:
            planned = {r.target for r in self.plan.live() if r.kind == "rescue"}
            for k in self.s.tracks:
                if k in planned:
                    gs = self.arrival_start(k)
                    if gs is not None and self.next_deadline(k) < gs and self._has_track_option(k):
                        return False          # fixed chain: tracks are mandatory
                elif self._has_rescue_option(k):
                    return False              # fixed chain: every target gets a rescue
        return True

    def _has_rescue_option(self, k):
        for g in self.s.team_pos:
            if len(self.plan.team_queue(g)) < MAX_TEAM_QUEUE:
                tf, pf = self.team_free(g)
                if tf + team_travel(pf, self.est(k)) - self.t0(k) <= T_SURV:
                    return True
        return False

    def _has_track_option(self, k):
        dl = self.next_deadline(k)
        return any(self.fit_uav(i, max(self.s.now, dl - TRACK_MARGIN - TRACK_WINDOW),
                                2 * TRACK_WINDOW, self.est(k), latest=max(self.s.now, dl)) is not None
                   for i in self.s.uav_pos)

    # ------------------------------------------------------------ transition
    def apply(self, c: Candidate) -> None:
        self.steps += 1
        if c.kind == "finish":
            self.finished = True
        else:
            st = Subtask(c.kind, c.exec_type, c.exec_id, c.start, c.end,
                         target=c.target, region=c.region, eta=c.eta, arrival=c.arrival)
            self.plan.subtasks.append(st)
        if self.steps >= MAX_BUILD_STEPS and self.can_finish():
            self.finished = True
