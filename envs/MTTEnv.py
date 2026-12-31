"""Ground-truth simulator of the multi-UAV search-and-rescue mission.

The environment knows the true target states and the true motion model. The agent
does not: it only receives what the UAVs sense and the teams report.

Per slot:
  births -> UAVs fly -> sensing (a UAV either measures the one target it is
  scheduled to measure with the narrow beam, or detects every target within R_D)
  -> uplink -> teams drive -> rescues and losses -> targets move.
"""
import numpy as np

from config.params import (NUM_UAVS, NUM_TEAMS, MAP_SIZE, T_SLOTS, DT, Q_TRUE,
                           V_MAX_TARGET, R_MIN, R_D, SNR_MIN, PLAN_DISSEMINATION)
from components import BS, UAV, Target, Team
from envs.ISAC import measure, radar_snr, in_beam, uplink_rate
from envs.rescue import apply_rescues, apply_expiry


class MTTEnv:
    def __init__(self, num_uavs=NUM_UAVS, num_teams=NUM_TEAMS,
                 map_size=MAP_SIZE, t_slots=T_SLOTS):
        self.num_uavs, self.num_teams = num_uavs, num_teams
        self.map_size, self.T = map_size, t_slots
        self.t = 0
        self.q_true = Q_TRUE

    # ------------------------------------------------------------------
    def reset(self, seed=None, q_true=None) -> dict:
        self.rng = np.random.default_rng(seed)
        self.q_true = Q_TRUE if q_true is None else float(q_true)
        self.t = 0
        self._next_id = 0
        L = self.map_size
        centre = np.array([L / 2, L / 2])
        self.bs = BS(centre)
        self.uavs = {i: UAV(i, centre + self.rng.uniform(-50, 50, 2)) for i in range(self.num_uavs)}
        self.teams = {g: Team(g, centre.copy()) for g in range(self.num_teams)}
        self.targets: dict = {}
        self.rescued_log, self.lost_log, self.detect_log = [], [], []
        self.total_utility = 0.0
        self.n_plan_updates = 0
        self.n_born_total = 0
        return self._obs([], [], [], [], [])

    def spawn_target(self) -> int:
        k = self._next_id
        self._next_id += 1
        L = self.map_size
        pos = self.rng.uniform(0.05 * L, 0.95 * L, size=2)
        spd = self.rng.uniform(0.0, V_MAX_TARGET)
        ang = self.rng.uniform(0.0, 2 * np.pi)
        self.targets[k] = Target(k, pos, spd * np.array([np.cos(ang), np.sin(ang)]),
                                 birth_slot=self.t, q=self.q_true)
        self.n_born_total += 1
        return k

    # ------------------------------------------------------------------
    def step(self, commands: dict, schedule=None) -> dict:
        """commands = {"uav":  {i: {"waypoint": p, "measure": k or None, "aim": p}},
                       "team": {g: {"serving": k or None, "goal": p or None}}}"""
        self.t += 1
        if schedule is not None and self.t in schedule.births:
            self.spawn_target()

        ucmd = commands.get("uav", {})
        for i, uav in self.uavs.items():
            uav.fly_to(ucmd.get(i, {}).get("waypoint"), self.map_size)

        # A plan update uses the communication part of this slot for the downlink, so
        # no sensing data reaches the BS in this slot.
        plan_dl = PLAN_DISSEMINATION and bool(commands.get("plan_update"))
        self.n_plan_updates += int(bool(commands.get("plan_update")))
        detections, measurements, misses = [], [], []
        for i, uav in self.uavs.items():
            if plan_dl or uplink_rate(uav.pos, self.bs.pos) < R_MIN:
                continue
            c = ucmd.get(i, {})
            k = c.get("measure")
            if k is not None:
                # narrow beam on one target
                if k not in self.targets:
                    misses.append((i, k, "gone"))
                    continue
                tp = self.targets[k].pos
                if radar_snr(uav.pos, tp) < SNR_MIN:
                    misses.append((i, k, "range"))
                elif not in_beam(uav.pos, c.get("aim", tp), tp):
                    misses.append((i, k, "beam"))
                else:
                    z, R, _ = measure(uav.pos, tp, self.rng)
                    measurements.append((i, k, z, R, uav.pos.copy()))
            else:
                # wide beam: every target within R_D is detected
                for k, tgt in self.targets.items():
                    if np.linalg.norm(tgt.pos - uav.pos) <= R_D:
                        z, R, _ = measure(uav.pos, tgt.pos, self.rng)
                        detections.append((i, k, z, R, uav.pos.copy()))
                        if tgt.detect_slot is None:
                            tgt.detect_slot = self.t
                            self.detect_log.append((k, tgt.birth_slot, self.t))

        tcmd = commands.get("team", {})
        for g, team in self.teams.items():
            c = tcmd.get(g, {})
            team.serving = c.get("serving")
            team.goal = c.get("goal")
            team.step()

        rescued = apply_rescues(self)
        for k, g, u in rescued:
            tgt = self.targets.pop(k)
            self.rescued_log.append((k, g, tgt.birth_slot, tgt.detect_slot, self.t, u))
            self.total_utility += u
        lost = apply_expiry(self)
        for k in lost:
            tgt = self.targets.pop(k)
            self.lost_log.append((k, tgt.birth_slot, tgt.detect_slot, self.t))

        for k, tgt in self.targets.items():
            tgt.step(self.map_size, self.rng)
        return self._obs(detections, measurements, misses, rescued, lost)

    def _obs(self, detections, measurements, misses, rescued, lost) -> dict:
        return {"t": self.t,
                "detections": detections, "measurements": measurements, "misses": misses,
                "rescued": rescued, "lost": lost,
                "uav_pos": {i: u.pos.copy() for i, u in self.uavs.items()},
                "team_pos": {g: tm.pos.copy() for g, tm in self.teams.items()}}

    # ------------------------------------------------------------------ metrics
    def metrics(self) -> dict:
        det = [(d - b) * DT for _, b, d in self.detect_log]
        res = [(T - b) * DT for _, _, b, _, T, _ in self.rescued_log]
        res_after_det = [(T - d) * DT for _, _, _, d, T, _ in self.rescued_log if d is not None]
        return {"total_utility": self.total_utility,
                "n_born": self.n_born_total,
                "n_detected": len(self.detect_log),
                "n_rescued": len(self.rescued_log),
                "n_lost": len(self.lost_log),
                "n_plan_updates": self.n_plan_updates,
                "mean_detection_delay": float(np.mean(det)) if det else float("nan"),
                "mean_rescue_delay": float(np.mean(res)) if res else float("nan"),
                "mean_rescue_after_detection": float(np.mean(res_after_det)) if res_after_det else float("nan")}
