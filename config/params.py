"""Simulation and agent parameters (Table I of the paper)."""
import numpy as np

# ---- Time ----
DT            = 0.5     # s, slot duration
T_SLOTS       = 3600    # eval horizon (1800 s = 30 min)
T_SLOTS_TRAIN = 3600    # training horizon (1800 s)
BIRTH_END_SLOT = 3200   # targets appear only up to this slot (1600 s); the rest drains

# ---- Scenario ----
MAP_SIZE  = 2000.0      # m, square area
NUM_UAVS  = 8
NUM_TEAMS = 2           # ground rescue teams, N_g

# ---- UAV ----
H     = 100.0           # m, altitude
V_MAX = 20.0            # m/s

# ---- Target motion (white-noise acceleration, eqs. (2)-(4)) ----
V_MAX_TARGET = 10.0 / 3.6  # m/s (10 km/h)
Q_TRUE       = 0.5         # (m/s^2)^2, nominal true acceleration noise intensity
# Training draws the true q per mission from this range (log-uniform), so the
# policy never sees a single fixed motion model.
Q_TRUE_RANGE = (0.05, 2.0)
# Prior the agent starts every mission from. Deliberately different from Q_TRUE:
# the agent has to correct it online (feedback / reflection).
Q_PRIOR      = 0.01

P_BIRTH = 0.05             # target birth probability per slot, uniform over the area (evaluation default)
P_BIRTH_RANGE = (0.03, 0.06)  # training: p_b drawn uniformly per mission


def f_mat(dt: float = DT) -> np.ndarray:
    return np.array([[1, 0, dt, 0],
                     [0, 1, 0, dt],
                     [0, 0, 1, 0],
                     [0, 0, 0, 1]], dtype=float)


def q_mat(q: float, dt: float = DT) -> np.ndarray:
    return q * np.array([[dt**4 / 4, 0,         dt**3 / 2, 0],
                         [0,         dt**4 / 4, 0,         dt**3 / 2],
                         [dt**3 / 2, 0,         dt**2,     0],
                         [0,         dt**3 / 2, 0,         dt**2]], dtype=float)


F_MAT = f_mat()

# ---- Radar / ISAC ----
PTX    = 1.0                       # W
GT_DBI = 17.0                      # dBi, UAV Tx
GR_DBI = 17.0                      # dBi, UAV Rx
GC_DBI = 0.0                       # dBi, BS Rx
GT, GR, GC = (10 ** (g / 10) for g in (GT_DBI, GR_DBI, GC_DBI))
F_C    = 3.5e9                     # Hz
LAMBDA = 3e8 / F_C                 # m (~0.086 m)
SIGMA0 = 1.0                       # m^2, RCS
N0_DBM = -110.0                    # dBm
N0     = 10 ** ((N0_DBM - 30) / 10)  # W
B      = 1e6                       # Hz
R_MIN  = 1e6                       # bps

SNR_MIN_DB = 20.0
SNR_MIN    = 10 ** (SNR_MIN_DB / 10)

TAU       = 0.5                    # sensing fraction of a slot
TAU_SENSE = TAU * DT
TAU_COMM  = (1.0 - TAU) * DT
# Plan dissemination: when a new plan is sent to the UAVs and teams, it occupies the
# communication part of the next slot, so no sensing data is uplinked in that slot.
PLAN_DISSEMINATION = True

# Measurement noise at unit SNR, R = diag(sigma_r0^2, sigma_theta0^2) / SNR
SIGMA_R2_0     = 3.4e3             # m^2   (3c^2 / (8 pi^2 B^2) at 1 MHz)
SIGMA_THETA2_0 = 3.1e-2            # rad^2 (theta_3dB^2 / (2 k_m^2), 17 dBi)

# Wide beam: every target within R_D (horizontal) of a UAV is detected in a slot
# in which the UAV is not measuring a single target.
R_D = 100.0                        # m
# Narrow beam: a measurement hits only if the true target lies inside the main
# lobe pointed at the estimate (half-power half-width of a ~23 deg beam).
BEAM_HALF_WIDTH = np.deg2rad(11.5)
# A UAV measuring a single target holds this horizontal standoff from its estimate
# instead of hovering overhead, where the horizontal bearing is ill-conditioned.
STANDOFF = 100.0                   # m

# ---- Ground teams ----
V_TEAM = 10.0                      # m/s
R_G    = 20.0                      # m, rescue radius around the TRUE position

# ---- Reward ----
# "rescue": 1 per rescued target (proposed); "utility": survival utility u_k;
# "rescue+utility": 1 + u_k. Returns are discounted by gamma ** (elapsed s) either way,
# so earlier rescues are still preferred.
REWARD = "rescue"
# Potential-based shaping (Ng et al., ICML 1999): Phi(s) = SHAPING_C x number of detected,
# unrescued targets; each transition adds gamma**dt * Phi(s') - Phi(s). A detection is paid
# when it happens, the same amount is taken back at the rescue or loss, so the optimal
# policy is unchanged. 0 disables shaping.
SHAPING_C = 0.5

# ---- Survival ----
XI     = 60.0                      # s, survival time constant
T_SURV = 600.0                     # s, lost with zero utility afterwards

# ---- Search regions (agent-side) ----
REGION_GRID = 4                    # REGION_GRID x REGION_GRID scan regions
CELL_SIZE   = 100.0                # m, resolution of the undetected-target belief map

# ---- Agent ----
ARRIVAL_LEAD    = 20.0   # s, an arrival track starts this long before the team's predicted arrival
TRACK_MARGIN    = 2.0    # s, a track measurement is placed this long before the re-acquire deadline
TRACK_WINDOW    = 6.0    # s, half-width of the window in which a track measurement may be taken
REACQ_K         = 3.0    # k-sigma of the predicted position that must fit in the beam footprint (L = 3, Lei et al. TCOM 2026)
SCAN_HORIZON    = 60.0   # s, length of a scan subtask when a UAV has nothing else scheduled
MAX_BUILD_STEPS = 40     # building steps per event before the plan is closed
PERIOD_SLOTS    = 40     # periodic replanning interval (ablation, and fallback heartbeat)
TEAM_LATE_S     = 15.0   # s, a team this late against its predicted arrival raises an event
NIS_EVENT       = 13.8   # normalized innovation squared above which an event is raised (chi2_2, 0.999)
# When the learned agent reasons:
#   "self"     no predefined events: the agent checks the state at times it chooses itself
#              (CHECK_DELAYS) and decides at each check whether to keep or rebuild the plan
#   "event"    predefined events; at each event the agent decides whether to keep or rebuild
#   "periodic" rebuild every PERIOD_SLOTS (ablation)
# Baselines always use "event" (rebuild at every event), as in their papers.
RL_EVENT_MODE   = "self"
CHECK_DELAYS    = (1.0, 2.0, 5.0, 10.0, 20.0)  # s, choices for the time to the next check ("self");
                                               # a single value gives a fixed check interval
REPLAN_GATE     = True   # "event" mode: at each event the policy chooses to keep the plan or rebuild it
MIN_REPLAN_GAP  = 10     # slots; prediction-error, idle and periodic events are not acted on more often

# Online q correction (covariance matching on the innovation sequence)
Q_ADAPT_WINDOW = 80      # innovations in the running window
Q_ADAPT_RATE   = 0.1     # step size of the multiplicative correction
Q_BOUNDS       = (1e-3, 2.0)

# ---- PPO ----
PPO_LR         = 3e-4
PPO_GAMMA      = 0.997   # per second (returns are discounted by gamma ** elapsed seconds)
PPO_LAMBDA     = 0.95
PPO_CLIP       = 0.2
PPO_EPOCHS     = 4
PPO_ENT_COEF   = 0.003
PPO_VF_COEF    = 0.5
PPO_MAX_GRAD   = 0.5
PPO_MINIBATCH  = 256
HIDDEN         = 64

# ---- Training ----
TRAIN_EPISODES      = 5000   # missions
NUM_WORKERS         = 16       # parallel processes collecting missions
MISSIONS_PER_UPDATE = 16      # missions per PPO update (= NUM_WORKERS, so no worker sits idle)
SAVE_EVERY          = 500     # missions between checkpoints
