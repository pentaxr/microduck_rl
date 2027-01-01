"""Stand + walk task for the 708 mm / 21-joint humanoid (DEC-043 in pentaxr/humanoid-project).

One policy does both: a zero velocity command means "stand still", anything else is a walking
direction from the phone controller. Built on the Microduck velocity recipe so that observation
noise, delays, NaN guards and BAM wiring stay in sync; this file only holds what differs because
the robot is 3x taller, has arms and a waist, and is driven by STS servos.

Observation (actor, 74): ang_vel(3) gravity(3) joint_pos(21) joint_vel(21) action(21) twist(3)
head(2: yaw, pitch). This is NOT the 61-D Microduck layout: the two robots never share a policy.
Foot sensors are not an input (DEC-042), base velocity is critic-only.
"""

import math
from copy import deepcopy

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr
from mjlab.envs import mdp as envs_mdp
from mjlab.managers import CurriculumTermCfg, EventTermCfg, RewardTermCfg, TerminationTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.velocity import mdp as velocity_mdp

from mjlab_microduck.robot.humanoid_constants import (
    HUMANOID_ROBOT_CFG,
    SINGLE_SUPPORT_KNEE_LIMIT,
)
from mjlab_microduck.tasks import mdp as microduck_mdp
from mjlab_microduck.tasks.microduck_velocity_env_cfg import (
    MicroduckRlCfg,
    make_microduck_velocity_env_cfg,
)
from mjlab_microduck.tasks.symmetry import HUMANOID_SYMMETRY_CFG

NUM_STEPS_PER_ENV = 24

# Left/right mirror loss. Run 2 turned the same way for both turn commands until iteration 1500.
ENABLE_SYMMETRY = True
# Share of envs commanded to stand, from the first iteration. Run 2 ramped it 2% -> 20% by 1500:
# marching in place had become the only thing the policy knew and no_stepping could not undo it.
STANDING_FRACTION = 0.2
_IT = NUM_STEPS_PER_ENV

# The STS loop is stiff (full torque at ~0.17 rad of error), so exploration noise of 1.0 must
# not mean 1 rad. Action-rate cost is per action^2: 0.09x the per-radian cost of scale 1.0.
ACTION_SCALE = 0.3

# Commands. Pass line of the strategy: 0.3 m/s forwards and backwards, 1.0 rad/s turning.
LIN_X, LIN_Y, ANG_Z = (-0.3, 0.35), (-0.2, 0.2), (-1.0, 1.0)
HEAD_RANGE = ((-1.0, 1.0), (-0.4, 0.55))  # neck_yaw, neck_pitch [rad], inside the joint ranges
HEAD_JOINTS = (r"^neck_yaw$", r"^neck_pitch$")

# Domain randomization (strategy document, to be narrowed by measurements on the real robot).
IMU_TILT_DEG = 2.0  # Microduck uses 6: here that is 42 mm of CoM error against a 23 mm margin
COM_RANGE = {0: (-0.010, 0.010), 1: (-0.005, 0.005), 2: (-0.010, 0.010)}
# Itemised mass is 2.31 kg, the budget estimate 2.43 kg: skewed upwards, per body.
MASS_SCALE = (0.95, 1.15)
SERVO_FRICTION_SCALE = (0.8, 1.2)
FLOOR_FRICTION = (0.5, 1.2)
PUSH_STAGES = ((0, 0.0), (1000, 0.1), (1500, 0.2), (2500, 0.3))  # iteration, m/s

# A fall is anything but the soles touching the floor, or the waist below MIN_HEIGHT (HOME 0.426,
# 0.37 with both knees at 75 deg). The 70 deg tilt limit alone let run 1 learn to crawl at 0.16 m.
GROUND_BODIES = r"^(torso|pelvis|head|(left|right)_(thigh|shank|upper_arm|forearm))$"
MIN_HEIGHT = 0.33

# Servo load check of run 5 (humanoid-project 06_rl_models/run5/servo_load.md): landings reached
# 1.6x stall at the ankle roll, leg-on-leg contact while side stepping 3.7x.
BODY_WEIGHT_N = 22.7  # 2.31 kg
IMPACT_FREE_RATIO = 1.5  # x body weight and foot, above what a smooth step needs

_STD_STANDING = {
    r".*hip_yaw.*": 0.1,
    r".*hip_roll.*": 0.08,
    r".*hip_pitch.*": 0.15,
    r".*knee.*": 0.15,
    r".*ankle.*": 0.1,
    r"^waist_yaw$": 0.1,
    r".*shoulder_pitch.*": 0.15,
    r".*shoulder_roll.*": 0.1,
    r".*elbow.*": 0.15,
}
_STD_WALKING = {
    r".*hip_yaw.*": 0.25,
    r".*hip_roll.*": 0.12,  # side stepping and weight shift need it, wide stance does not
    r".*hip_pitch.*": 0.4,
    r".*knee.*": 0.4,
    r".*ankle.*": 0.25,
    r"^waist_yaw$": 0.2,
    r".*shoulder_pitch.*": 0.35,  # arm swing is welcome
    r".*shoulder_roll.*": 0.1,
    r".*elbow.*": 0.25,
}


def make_humanoid_velocity_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = make_microduck_velocity_env_cfg(play=play)

    # ── Robot, sensors ───────────────────────────────────────────────────────
    cfg.scene.entities = {"robot": HUMANOID_ROBOT_CFG}
    cfg.viewer.body_name = "torso"
    cfg.viewer.distance = 1.6
    feet = ContactSensorCfg(
        name="feet_ground_contact",
        # Per BODY: each sole is two boxes (heel, forefoot) and only the sole can collide.
        primary=ContactMatch(mode="body", pattern=r"^(left_foot|right_foot)$", entity="robot"),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found", "force"),
        reduce="netforce",
        num_slots=1,
        track_air_time=True,
        history_length=cfg.decimation,
    )
    self_collision = ContactSensorCfg(
        name="self_collision",
        primary=ContactMatch(mode="subtree", pattern="torso", entity="robot"),
        secondary=ContactMatch(mode="subtree", pattern="torso", entity="robot"),
        fields=("found", "force"),
        history_length=cfg.decimation,
        reduce="none",
        num_slots=1,
    )
    body_ground = ContactSensorCfg(
        name="body_ground_contact",
        primary=ContactMatch(mode="body", pattern=GROUND_BODIES, entity="robot"),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found",),
        reduce="none",
        num_slots=1,
    )
    foot_height = next(s for s in cfg.scene.sensors if s.name == "foot_height_scan")
    cfg.scene.sensors = (feet, self_collision, body_ground, foot_height)

    cfg.terminations["body_ground_contact"] = TerminationTermCfg(
        func=velocity_mdp.illegal_contact, params={"sensor_name": body_ground.name}
    )
    cfg.terminations["too_low"] = TerminationTermCfg(
        func=envs_mdp.root_height_below_minimum, params={"minimum_height": MIN_HEIGHT}
    )

    cfg.actions["joint_pos"].scale = ACTION_SCALE

    del cfg.curriculum["standing_envs"]
    cfg.commands["twist"].rel_standing_envs = STANDING_FRACTION

    # ── Commands ─────────────────────────────────────────────────────────────
    twist = cfg.commands["twist"]
    twist.ranges.lin_vel_x, twist.ranges.lin_vel_y, twist.ranges.ang_vel_z = LIN_X, LIN_Y, ANG_Z
    cfg.commands["head_pose"].ranges = tuple((0.05 * lo, 0.05 * hi) for lo, hi in HEAD_RANGE)
    cfg.commands["head_pose"].zero_command_prob = 0.2
    del cfg.commands["body_pose"], cfg.rewards["body_pose_tracking"], cfg.curriculum["body_pose_range"]
    for group in ("actor", "critic"):
        del cfg.observations[group].terms["body_command"]
    cfg.curriculum["head_pose_range"].params["range_stages"] = [
        {"step": it * _IT, "ranges": tuple((f * lo, f * hi) for lo, hi in HEAD_RANGE)}
        for it, f in ((0, 0.05), (1000, 0.15), (1500, 0.35), (2000, 0.65), (2500, 1.0))
    ]
    for name in ("head_pose_tracking", "head_pose_bias"):
        cfg.rewards[name].params["joint_patterns"] = HEAD_JOINTS
    cfg.rewards["head_pose_tracking"].weight = 1.0  # a 26 g head: a nicety, not a balance problem

    # ── Rewards ──────────────────────────────────────────────────────────────
    r = cfg.rewards
    r["pose"].params.update(
        std_standing=_STD_STANDING,
        std_walking=_STD_WALKING,
        std_running=_STD_WALKING,
        asset_cfg=SceneEntityCfg("robot", joint_names=(r"^(?!passive_|neck_).*",)),
    )
    r["upright"].params["asset_cfg"] = SceneEntityCfg("robot", body_names=("torso",))
    r["body_ang_vel"].params["asset_cfg"] = SceneEntityCfg("robot", body_names=("torso",))
    r["dof_pos_limits"].params["asset_cfg"] = SceneEntityCfg("robot", joint_names=(r"^(?!passive_).*",))
    # Leg 0.31 m vs ~0.1 m: natural step time grows with sqrt(length), ~1.7x.
    r["air_time"].func = microduck_mdp.feet_air_time_single_support
    r["air_time"].params.update(threshold_min=0.2, threshold_max=0.45)
    r["foot_clearance"].params["target_height"] = 0.035
    r["foot_swing_height"].params["target_height"] = 0.035
    r["stance_knee_limit"] = RewardTermCfg(
        func=microduck_mdp.single_support_knee_flexion,
        weight=-10.0,  # 0.1 rad (6 deg) over the limit costs 1.0/step
        params={
            "sensor_name": "feet_ground_contact",
            "limit_rad": SINGLE_SUPPORT_KNEE_LIMIT,
            "asset_cfg": SceneEntityCfg("robot", joint_names=("left_knee", "right_knee"), preserve_order=True),
        },
    )
    # Needed from iteration 0 (see STANDING_FRACTION). Run 2 stood up fine but marched in place at zero command (97% single support at iteration
    # 1500): nothing charged for it. Costs 2.0/step per raised foot, only at an exactly zero command.
    r["no_stepping"] = RewardTermCfg(
        func=microduck_mdp.no_stepping_penalty,
        weight=-2.0,
        params={"sensor_name": "feet_ground_contact", "command_name": "twist", "command_threshold": 0.01},
    )
    # Run 3 (no_stepping -1.0 alone) stood on both feet 86% of the time at iteration 250 and 3% at 500:
    # the walk spread to the zero command. A dense pull back to HOME gives the way out a gradient.
    r["stand_still"] = RewardTermCfg(
        func=microduck_mdp.joint_deviation_at_zero_command,
        weight=-1.0,
        params={
            "command_name": "twist",
            "command_threshold": 0.01,
            "asset_cfg": SceneEntityCfg("robot", joint_names=(r"^(?!passive_|neck_).*",)),
        },
    )
    # Run 4 at iteration 750 shook its arms and waist at 5.7 Hz while standing (shoulder roll 2.6 rad/s
    # rms, inside the deadband of stand_still), which twists the body and lifts the feet.
    r["still_joints"] = RewardTermCfg(
        func=microduck_mdp.joint_vel_l2_at_zero_command,
        weight=-0.01,  # that shake costs about 0.25/step
        params={
            "command_name": "twist",
            "command_threshold": 0.01,
            "asset_cfg": SceneEntityCfg("robot", joint_names=(r"^(?!passive_|neck_).*",)),
        },
    )
    # Run 4 walked with 1.8 rad/s of yaw twist per step and ignored turn commands of up to 1 rad/s.
    r["track_angular_velocity"].func = microduck_mdp.track_mean_yaw_rate
    r["track_angular_velocity"].params["tau_s"] = 0.9  # about one gait cycle
    r["foot_impact"] = RewardTermCfg(
        func=microduck_mdp.foot_impact_over_body_weight,
        # Run 5's policy peaks over 1.5x in 6% of its foot contacts: about -0.17/step of a 9/step stack.
        weight=-3.0,
        params={
            "sensor_name": "feet_ground_contact",
            "body_weight_n": BODY_WEIGHT_N,
            "free_ratio": IMPACT_FREE_RATIO,
        },
    )
    # Counted per 5 ms substep (up to 4 per step) instead of once per control step.
    r["self_collisions"].params["force_threshold"] = 1.0
    r["self_collisions"].weight = -4.0
    # Same per-radian smoothness as Microduck's -0.1 -> -1.0 ramp, at ACTION_SCALE.
    scale2 = ACTION_SCALE**2
    r["action_rate_l2"].weight = -0.1 * scale2
    for stage in cfg.curriculum["action_rate_weight"].params["weight_stages"]:
        stage["weight"] *= scale2

    # ── Events: resets and domain randomization ──────────────────────────────
    e = cfg.events
    e["reset_base"].params["pose_range"]["z"] = (0.0, 0.01)  # on top of HOME_HEIGHT
    e["foot_friction"].params["asset_cfg"].geom_names = (r"^(left|right)_foot_(heel|fore)_collision$",)
    e["foot_friction"].params["ranges"] = FLOOR_FRICTION
    e.pop("base_com", None)  # replaced by randomize_com
    e.pop("randomize_head_com", None)
    cfg.curriculum.pop("head_com_range", None)
    cfg.curriculum.pop("com_range", None)
    e["randomize_com"] = EventTermCfg(
        func=dr.body_ipos,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=("torso",)),
            "operation": "add",
            "ranges": COM_RANGE,
        },
    )
    e["randomize_mass_inertia"].params.update(
        asset_cfg=SceneEntityCfg("robot", body_names=(".*",)),
        alpha_range=tuple(0.5 * math.log(s) for s in MASS_SCALE),
    )
    e["randomize_joint_friction"].params["scale_range"] = SERVO_FRICTION_SCALE
    e["randomize_armature"].params["asset_cfg"] = SceneEntityCfg("robot", joint_names=(r"^(?!passive_).*",))

    def push(v: float) -> dict:
        return {"x": (-v, v), "y": (-v, v)}

    e["push_robot"].params["velocity_range"] = push(PUSH_STAGES[-1][1] if play else 0.0)
    if not play:
        cfg.curriculum["push_range"] = CurriculumTermCfg(
            func=microduck_mdp.push_curriculum,
            params={
                "event_name": "push_robot",
                "push_stages": [{"step": it * _IT, "velocity_range": push(v)} for it, v in PUSH_STAGES],
            },
        )
    for term in ("base_ang_vel", "projected_gravity"):
        cfg.observations["actor"].terms[term].params["max_angle_deg"] = IMU_TILT_DEG

    # 2 boxes per foot (16 points) plus self contacts; 21 friction + limit rows.
    cfg.sim.nconmax = 60
    cfg.sim.njmax = 300
    return cfg


HumanoidVelocityRlCfg = deepcopy(MicroduckRlCfg)
HumanoidVelocityRlCfg.experiment_name = "humanoid_velocity"
HumanoidVelocityRlCfg.run_name = "humanoid_velocity"
HumanoidVelocityRlCfg.max_iterations = 5_000
# 21 action dimensions: at 0.01 the noise grew to std 1.85 and made up nearly all of action_rate.
HumanoidVelocityRlCfg.algorithm.entropy_coef = 0.005
if ENABLE_SYMMETRY:
    HumanoidVelocityRlCfg.algorithm.symmetry_cfg = dict(HUMANOID_SYMMETRY_CFG)
