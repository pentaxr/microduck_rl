"""Invariants of the 21-joint humanoid model, STS servo model and stand + walk cfg (CPU only)."""

import math
import re

import mujoco
import numpy as np
import pytest
import torch
from bam.model import load_model

import mjlab_microduck.tasks  # noqa: F401  (registers tasks)
from mjlab_microduck.actuator.feetech_sts import motor_torque_for_stall
from mjlab_microduck.robot import humanoid_constants as hc
from mjlab_microduck.tasks import humanoid_velocity_env_cfg as hv
from mjlab_microduck.tasks import mdp as microduck_mdp


@pytest.fixture(scope="module")
def model():
    return hc.get_humanoid_spec().compile()


def _joints(m):
    return [m.joint(i).name for i in range(1, m.njnt)]


def _home(m):
    d = mujoco.MjData(m)
    d.qpos[2] = hc.HOME_HEIGHT
    for n in _joints(m):
        if not n.startswith("passive_"):
            d.joint(n).qpos = next(v for p, v in hc.HOME_JOINT_POS.items() if re.match(p, n))
    mujoco.mj_forward(m, d)
    return d


def test_21_joints_and_mass(model):
    assert model.nu == 21 and len(_joints(model)) == 21
    assert 2.2 < model.body_mass.sum() < 2.5
    # left and right are mirror images
    for i in range(1, model.nbody):
        n = model.body(i).name
        if n.startswith("left_"):
            o = model.body(n.replace("left_", "right_"))
            assert o.mass[0] == pytest.approx(model.body_mass[i], rel=1e-6)
            assert np.allclose(o.ipos, model.body_ipos[i] * [1, -1, 1], atol=1e-6)


def test_joint_signs(model):
    """Equal left/right values are a symmetric pose; + roll goes outwards; knee flexion folds back."""
    d = _home(model)
    foot = lambda s: d.site(f"{s}_foot").xpos.copy()
    y0 = foot("left")[1]
    for s in ("left", "right"):
        d.joint(f"{s}_hip_roll").qpos += 0.2
    mujoco.mj_forward(model, d)
    assert foot("left")[1] > y0 + 0.03
    assert np.allclose(foot("left") * [1, -1, 1], foot("right"), atol=1e-6)
    x0 = foot("left")[0]
    d.joint("left_knee").qpos += 0.5
    mujoco.mj_forward(model, d)
    assert foot("left")[0] < x0 - 0.03


def test_backlash_twin(model):
    m = hc.get_humanoid_backlash_spec().compile()
    names = _joints(m)
    assert [n for n in names if not n.startswith("passive_")] == _joints(model)
    assert sum(bool(re.match(r"^passive_.*_backlash$", n)) for n in names) == 21
    assert m.nu == 21 and m.body_mass.sum() == pytest.approx(model.body_mass.sum())


def test_every_joint_has_one_servo_type(model):
    for n in _joints(model):
        assert bool(re.match(hc._STRONG, n)) != bool(re.match(hc._WEAK, n)), n
    assert sum(bool(re.match(hc._STRONG, n)) for n in _joints(model)) == 8


def test_home_is_flat_footed_and_stable(model):
    spec = hc.get_humanoid_spec()
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05])
    m = spec.compile()
    rng = np.random.default_rng(0)
    for _ in range(4):
        d = _home(m)
        for s in ("left", "right"):
            assert abs(d.site(f"{s}_foot").xpos[2]) < 1.5e-3
        d.ctrl[:] = d.qpos[7:]
        d.qpos[7:] += rng.uniform(-0.02, 0.02, 21)
        d.qvel[:] = rng.normal(0, 0.05, m.nv)
        for _ in range(int(3 / m.opt.timestep)):
            mujoco.mj_step(m, d)
        up = d.body("torso").xmat.reshape(3, 3)[2, 2]
        assert math.degrees(math.acos(min(up, 1.0))) < 2.0
        assert d.body("torso").xpos[2] > hc.HOME_HEIGHT - 0.01


@pytest.mark.parametrize("cfg", hc.HUMANOID_ACTUATORS)
def test_servo_delivers_catalogue_stall_torque(cfg):
    """Bisected motor cap minus m6 friction at rest = catalogue stall; and 11.3 V can reach it."""
    model = load_model(cfg.json_path)
    cap, out = motor_torque_for_stall(model, cfg.stall_torque), cfg.stall_torque
    f = (
        model.friction_base.value + model.friction_stribeck.value
        + abs(model.load_friction_external.value * out - model.load_friction_motor.value * cap)
        + abs(model.load_friction_external_stribeck.value * out - model.load_friction_motor_stribeck.value * cap)
        + model.load_friction_external_quad.value * out**2
    )
    assert cap - f == pytest.approx(out, abs=1e-3)
    assert 11.3 * 0.97 * model.kt.value / model.R.value > cap


def test_target_smoothing_restarts_per_env():
    act = load_model(hc.HUMANOID_ACTUATORS[1].json_path).actuator
    from bam.actuator import TorchBackend

    act.backend = TorchBackend()
    q = torch.zeros(2, 3)
    target = torch.full((2, 3), 0.5)
    act.compute_control(target, q, q, 0.005)
    step = act.model.max_velocity.value * 0.005
    assert torch.allclose(act.q_target_smooth, torch.full((2, 3), step))
    act.q_target_smooth[1] = torch.nan
    act.compute_control(target, q + 0.2, q, 0.005)
    assert torch.allclose(act.q_target_smooth[0], torch.full((3,), 2 * step))
    assert torch.allclose(act.q_target_smooth[1], torch.full((3,), 0.2 + step))


def test_reward_signs_and_selectors(model):
    cfg = hv.make_humanoid_velocity_env_cfg()
    assert cfg.rewards["stance_knee_limit"].weight < 0
    assert cfg.rewards["action_rate_l2"].weight < 0
    pose = cfg.rewards["pose"].params
    pat = pose["asset_cfg"].joint_names[0]
    posed = [n for n in _joints(model) if re.match(pat, n)]
    assert len(posed) == 19  # all but the two neck joints
    for std in (pose["std_standing"], pose["std_walking"]):
        for n in posed:
            assert sum(bool(re.fullmatch(p, n)) for p in std) == 1, n
    bodies = {model.body(i).name for i in range(model.nbody)}
    assert {"torso", "left_foot", "right_foot"} <= bodies
    assert "body_command" not in cfg.observations["actor"].terms
    assert "base_com" not in cfg.events


def test_microduck_cfg_is_untouched():
    from mjlab_microduck.tasks.microduck_velocity_env_cfg import MicroduckRlCfg, make_microduck_velocity_env_cfg

    hv.make_humanoid_velocity_env_cfg()
    cfg = make_microduck_velocity_env_cfg()
    assert cfg.rewards["action_rate_l2"].weight == -0.1
    assert cfg.actions["joint_pos"].scale == 1.0
    assert MicroduckRlCfg.experiment_name == "velocity"


def test_stance_knee_cost_only_in_single_support():
    class _O:  # attribute bag
        def __init__(self, **k):
            self.__dict__.update(k)

    lim = hc.SINGLE_SUPPORT_KNEE_LIMIT
    knees = torch.tensor([[lim + 0.1, 0.0]] * 4 + [[0.0, lim + 0.1]])
    found = torch.tensor([[1, 0], [1, 1], [0, 1], [0, 0], [0, 1]]).float()
    env = _O(
        num_envs=5,
        scene={"robot": _O(data=_O(joint_pos=knees)), "feet": _O(data=_O(found=found))},
    )
    cost = microduck_mdp.single_support_knee_flexion(env, "feet", lim, _O(name="robot", joint_ids=[0, 1]))
    assert torch.allclose(cost, torch.tensor([0.1, 0.0, 0.0, 0.0, 0.1]), atol=1e-6)


def test_air_time_needs_the_other_foot_on_the_ground():
    class _O:
        def __init__(self, **k):
            self.__dict__.update(k)

    # stepping, both feet kicking in the air (the crawl of run 1), standing command, too long
    air = torch.tensor([[0.3, 0.0], [0.3, 0.3], [0.3, 0.0], [0.6, 0.0]])
    found = (air == 0).float()
    cmd = torch.tensor([[0.3, 0, 0], [0.3, 0, 0], [0.0, 0, 0], [0.3, 0, 0]])
    env = _O(
        num_envs=4,
        scene={"feet": _O(data=_O(current_air_time=air, found=found))},
        extras={"log": {}},
        command_manager=_O(get_command=lambda _: cmd),
    )
    rew = microduck_mdp.feet_air_time_single_support(env, "feet", 0.2, 0.45, "twist", 0.01)
    assert rew.tolist() == [1.0, 0.0, 0.0, 0.0]


def test_every_non_foot_collider_ends_the_episode(model):
    cfg = hv.make_humanoid_velocity_env_cfg()
    assert {"body_ground_contact", "too_low"} <= set(cfg.terminations)
    assert cfg.rewards["air_time"].func is microduck_mdp.feet_air_time_single_support
    colliding = {
        model.body(model.geom_bodyid[i]).name
        for i in range(model.ngeom)
        if (model.geom(i).name or "").endswith("_collision")
    }
    missed = {b for b in colliding if not re.match(hv.GROUND_BODIES, b)}
    assert missed == {"left_foot", "right_foot"}


def test_marching_in_place_costs_only_at_zero_command():
    class _O:
        def __init__(self, **k):
            self.__dict__.update(k)

    term = hv.make_humanoid_velocity_env_cfg().rewards["no_stepping"]
    assert term.weight < 0
    found = torch.tensor([[1, 1], [1, 0], [0, 0], [1, 0], [1, 0]]).float()
    cmd = torch.tensor([[0, 0, 0], [0, 0, 0], [0, 0, 0], [0.1, 0, 0], [0, 0, 0.1]])
    env = _O(
        scene=_O(sensors={"feet_ground_contact": _O(data=_O(found=found))}),
        command_manager=_O(get_command=lambda _: cmd),
    )
    assert term.func(env, **term.params).tolist() == [0.0, 1.0, 2.0, 0.0, 0.0]

    still = hv.make_humanoid_velocity_env_cfg().rewards["stand_still"]
    assert still.weight < 0
    q = torch.tensor([[0.0, 0.04], [0.55, 0.0], [0.55, -0.25], [0.55, 0.55], [0.55, 0.55]])
    env.scene = {"robot": _O(data=_O(joint_pos=q, default_joint_pos=torch.zeros(5, 2)))}
    cost = still.func(env, "twist", 0.01, _O(name="robot", joint_ids=slice(None)))
    assert torch.allclose(cost, torch.tensor([0.0, 0.5, 0.7, 0.0, 0.0]), atol=1e-6)


    shake = hv.make_humanoid_velocity_env_cfg().rewards["still_joints"]
    assert shake.weight < 0
    env.scene["robot"].data.joint_vel = torch.tensor([[0.0, 0.0], [2.0, 1.0], [0, -3.0], [2.0, 2.0], [2.0, 2.0]])
    cost = shake.func(env, "twist", 0.01, _O(name="robot", joint_ids=slice(None)))
    assert cost.tolist() == [0.0, 5.0, 9.0, 0.0, 0.0]


def test_turn_reward_ignores_gait_twist_but_not_heading():
    class _O:
        def __init__(self, **k):
            self.__dict__.update(k)

    cfg = hv.make_humanoid_velocity_env_cfg().rewards["track_angular_velocity"]
    assert cfg.weight > 0
    w = torch.zeros(4, 3)
    cmd = torch.tensor([[0, 0, 1.0], [0, 0, 1.0], [0, 0, -1.0], [0, 0, -1.0]])
    env = _O(
        num_envs=4,
        device="cpu",
        step_dt=0.02,
        scene={"robot": _O(data=_O(root_link_ang_vel_b=w))},
        command_manager=_O(get_command=lambda _: cmd),
    )
    term = cfg.func(cfg, env)
    params = {k: v for k, v in cfg.params.items() if k != "asset_cfg"}
    total = torch.zeros(4)
    for i in range(500):
        twist = 2.5 * math.sin(2 * math.pi * 1.1 * i * 0.02)
        w[:, 2] = torch.tensor([1.0, 0.0, -1.0, 1.0]) + twist  # follows, ignores, follows, wrong way
        out = term(env, **params)
        if i >= 250:
            total += out / 250
    assert total[0] > 0.7 and total[2] > 0.7
    assert total[1] < 0.3 and total[3] < 0.05
    term.reset(torch.tensor([1]))
    assert term._error[1] == 0 and term._error[3] != 0


def test_hard_landings_cost_and_body_weight_matches_the_model(model):
    class _O:
        def __init__(self, **k):
            self.__dict__.update(k)

    cfg = hv.make_humanoid_velocity_env_cfg()
    term = cfg.rewards["foot_impact"]
    assert term.weight < 0 and cfg.rewards["self_collisions"].weight < 0
    w = term.params["body_weight_n"]
    assert abs(w - model.body_mass.sum() * 9.81) < 0.02 * w
    history = {s.name: getattr(s, "history_length", 0) for s in cfg.scene.sensors}
    assert history["feet_ground_contact"] == history["self_collision"] == cfg.decimation
    force = torch.zeros(3, 2, 4, 3)
    force[0, 0, :, 2] = 1.2 * w  # a normal step
    force[1, 0, 2, 2] = 3.0 * w  # one 5 ms spike, gone at the control step
    force[2, :, 0, 2] = 2.0 * w  # both feet
    env = _O(scene={"feet_ground_contact": _O(data=_O(force_history=force))})
    assert torch.allclose(term.func(env, **term.params), torch.tensor([0.0, 1.5, 1.0]), atol=1e-5)


def test_mirror_tables_match_the_physics(model):
    """Random joint targets and their mirror image must produce mirrored motion."""
    from mjlab_microduck.tasks.symmetry import _HUM_PERM, _HUM_SIGN

    rng = np.random.default_rng(1)
    u = rng.uniform(-0.3, 0.3, 21)
    sign = np.array(_HUM_SIGN)

    def run(offset):
        d = _home(model)
        d.ctrl[:] = d.qpos[7:] + offset
        for _ in range(10):  # still moving: the servos settle within ~0.2 s
            mujoco.mj_step(model, d)
        return d.qpos[7:].copy(), d.sensor("imu_ang_vel").data.copy(), d.qvel[:3].copy()

    q, w, v = run(u)
    qm, wm, vm = run(u[_HUM_PERM] * sign)
    assert np.abs(w).max() > 0.1
    assert np.allclose(qm, q[_HUM_PERM] * sign, atol=2e-3)
    assert np.allclose(wm, w * [-1, 1, -1], atol=2e-2)
    assert not np.allclose(wm, w, atol=5e-2)
    assert np.allclose(vm, v * [1, -1, 1], atol=2e-2)


def test_mirror_covers_the_actor_observation():
    from mjlab_microduck.tasks.symmetry import _HUM_OBS_PERM, _HUM_OBS_SIGN

    assert list(hv.make_humanoid_velocity_env_cfg().observations["actor"].terms) == [
        "base_ang_vel", "projected_gravity", "joint_pos", "joint_vel", "actions", "command", "head_command",
    ]
    assert len(_HUM_OBS_PERM) == len(_HUM_OBS_SIGN) == 74
    assert [_HUM_OBS_PERM[i] for i in _HUM_OBS_PERM] == list(range(74))


def test_standing_is_trained_from_the_start():
    cfg = hv.make_humanoid_velocity_env_cfg()
    assert cfg.commands["twist"].rel_standing_envs == 0.2 and "standing_envs" not in cfg.curriculum
    assert hv.HumanoidVelocityRlCfg.algorithm.symmetry_cfg["use_mirror_loss"]
    assert hv.MicroduckRlCfg.algorithm.symmetry_cfg is None and hv.MicroduckRlCfg.algorithm.entropy_coef == 0.01
