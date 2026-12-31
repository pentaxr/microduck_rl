"""BAM actuator for the Feetech STS bus servos of the 21-joint humanoid (STS3215 / STS3250, 12 V).

Differences from the XL330 path (``friction_dr_bam.py``):

* the STS firmware rate-limits its internal target (``max_velocity``), so the control law has
  state; it lives per env and joint here and restarts from the measured angle on reset;
* the 12 V fit of BAM was made at small loads and extrapolates to a stall torque far above the
  catalogue, so the motor torque is capped so that the OUTPUT torque at stall equals the
  catalogue value (``stall_torque``), friction included;
* the servos form two groups with different motors but ONE battery: supply voltage and sag are
  shared through a per-entity bus instead of being drawn per group.

``params/sts3215_12v_m6.json`` is Rhoban's 12 V identification (github.com/Rhoban/bam, Apache-2.0,
``params/feetech_sts3215_12V/m6.json``). ``params/sts3250_12v_m6_estimated.json`` is NOT a
measurement: it is the STS3215 fit scaled by catalogue stall torque (50/30) and no-load speed
(0.222/0.133). Replace it once an STS3250 has been identified on the test bench.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from bam.actuators import actuators as _bam_actuators
from bam.feetech.actuator import STS3215Actuator
from bam.testbench import Pendulum

from mjlab_microduck.actuator.friction_dr_bam import (
    BacklashEncoderBamActuator,
    BacklashEncoderBamActuatorCfg,
)


class _StsControl(STS3215Actuator):
    """STS control law with vectorized, resettable target smoothing and a torque cap."""

    def __init__(self) -> None:
        super().__init__(Pendulum)
        self.vin = 12.0
        self.q_target_smooth = None  # NaN entries restart from the measured angle
        self.motor_torque_cap: float | None = None

    def compute_control(self, q_target, q, dq, dt):
        if self.q_target_smooth is None:
            self.q_target_smooth = q.clone()
        else:
            fresh = torch.isnan(self.q_target_smooth)
            self.q_target_smooth = torch.where(fresh, q, self.q_target_smooth)
        return super().compute_control(q_target, q, dq, dt)

    def compute_torque(self, control, torque_enable, q, dq):
        tau = super().compute_torque(control, torque_enable, q, dq)
        cap = self.motor_torque_cap
        return tau if cap is None else torch.clamp(tau, -cap, cap)


_bam_actuators.setdefault("humanoid_sts", _StsControl)


def motor_torque_for_stall(model, stall_torque: float) -> float:
    """Motor-side torque at which the m6 friction model delivers ``stall_torque`` at rest.

    Solves tau_m - tau_out = friction(tau_m, tau_out) at zero speed while driving the load.
    """
    ke, km = model.load_friction_external.value, model.load_friction_motor.value
    kes, kms = model.load_friction_external_stribeck.value, model.load_friction_motor_stribeck.value
    base = model.friction_base.value + model.friction_stribeck.value
    out = stall_torque
    lo, hi = out, 4 * out
    for _ in range(60):
        m = 0.5 * (lo + hi)
        friction = (
            base
            + abs(ke * out - km * m)
            + abs(kes * out - kms * m)
            + model.load_friction_external_quad.value * out**2
        )
        lo, hi = (m, hi) if m - friction < out else (lo, m)
    return hi


class StsBamActuator(BacklashEncoderBamActuator):
    """STS servo group: smoothing reset, catalogue torque cap, battery shared by all groups."""

    cfg: "StsBamActuatorCfg"

    def initialize(self, mj_model, model, data, device) -> None:
        super().initialize(mj_model, model, data, device)
        act = self._bam_model.actuator
        act.q_target_smooth = None
        act.motor_torque_cap = motor_torque_for_stall(self._bam_model, self.cfg.stall_torque)
        # One battery per robot: the first group to initialize owns voltage and wiring gain.
        bus = getattr(self.entity, "_sts_battery_bus", None)
        if bus is None or bus["vin"].shape[0] != data.nworld or bus["data"] is not data:
            bus = dict(vin=self.vin_tensor, gain=self.vin_drop_gain, groups=[], data=data)
            self.entity._sts_battery_bus = bus
        bus["groups"].append(self)
        self._bus = bus
        self.vin_drop_gain = None  # sag is applied from the bus, not per group

    def bus_voltage(self) -> torch.Tensor:
        bus = self._bus
        if bus["gain"] is None:
            return bus["vin"]
        load = sum(g._prev_motor_torque.abs().sum(dim=-1, keepdim=True) for g in bus["groups"])
        vin = bus["vin"] - bus["gain"] * load
        return vin if self.cfg.vin_min is None else torch.clamp(vin, min=self.cfg.vin_min)

    def compute(self, cmd) -> torch.Tensor:
        self.vin_tensor = self.bus_voltage()
        return super().compute(cmd)

    def reset(self, env_ids=None) -> None:
        super().reset(env_ids)
        act = self._bam_model.actuator
        if act.q_target_smooth is not None:
            act.q_target_smooth[slice(None) if env_ids is None else env_ids] = torch.nan


@dataclass(kw_only=True)
class StsBamActuatorCfg(BacklashEncoderBamActuatorCfg):
    """BAM cfg for one STS servo type. Reads through backlash joints when the model has them."""

    stall_torque: float = 2.94
    """Catalogue stall torque at the output [N m]."""

    def build(self, entity, target_ids, target_names) -> StsBamActuator:
        return StsBamActuator(self, entity, target_ids, target_names)
