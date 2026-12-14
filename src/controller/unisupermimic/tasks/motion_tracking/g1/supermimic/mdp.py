# Changed after the import from Uni-SuperMimic b052447; see src/controller/UPSTREAM.md.
"""Differentiable SuperMimic observations, goals, rewards, and terminations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, overload

import torch

from unisupermimic.rl.algos.supermimic.geometry import (
    invariant_features,
    mat_to_6d,
    rot_angle_sq,
    yaw_mat,
)
from unisupermimic.rl.contracts.supermimic import State

from .kinematics import G1Kinematics
from .motion import CONTROL_DT, MotionLib, Reference
from .robot import G1_JOINT_NAMES, _kd, _kp, action_scale, motor_of
from .task import GETUP_WEIGHT, PERSIST_STEPS, REGIME_R, REGIME_T, TRANSITION_STEPS, Task

STATE_DIM = 71
NUM_J = 29
OBS_DIM = 29 + 29 + 3 + 3 + 29 + 6
GOAL_FRAME_DIM = 73
XI_DIM = 33
# SONIC-style randomization (env.commands.motion.sonic_dr): mass scales of these bodies after the 33 entries.
SONIC_MASS_BODIES = ("torso_link", "left_wrist_yaw_link", "right_wrist_yaw_link")
XI_SONIC_DIM = len(SONIC_MASS_BODIES)
XI_SONIC_MASS = slice(XI_DIM, XI_DIM + XI_SONIC_DIM)
INV_DIM = 1 + 6 + 3 + 3 + 29 + 29
CRITIC_EXTRA = 29 + 14 * 3 + 3 + 6 + XI_DIM
GETUP_ERR_DIM = 29 + 14 * 3 + 3 + 6  # joint, body, root and 6D rotation errors against a reference frame

OBS_NOISE = torch.cat(
    (
        torch.full((29,), 0.01),
        torch.full((29,), 0.5),
        torch.full((3,), 0.2),
        torch.full((3,), 0.05),
        torch.zeros(29),
        torch.full((6,), 0.05),
    )
)
OBS_SCALE = torch.cat(
    (
        torch.ones(29),
        torch.full((29,), 0.1),
        torch.full((3,), 0.25),
        torch.ones(3),
        torch.ones(29),
        torch.ones(6),
    )
)
MAX_STEP_REWARD = (4 * 1.0 + 2 * 0.5) * CONTROL_DT


@dataclass
class RewardCfg:
    body_pos_std: float = 0.3
    body_ori_std: float = 0.4
    body_linvel_std: float = 1.0
    body_angvel_std: float = 3.14
    root_pos_std: float = 0.3
    root_ori_std: float = 0.4
    w_action_rate: float = -0.1
    w_joint_limit: float = -2.0
    soft_limit_factor: float = 0.9
    term_height: float = 0.25
    term_tilt: float = 0.8
    # Power limit (off by default): mechanical power P = sum_j |tau_j qd_j| in W, with tau the PD-law torque at s'
    # for the action a (clipped to the effort limits). Linear penalty per W in T (and the task-off reward) and in
    # R/X, plus in R/X a squared penalty on the share of P above a budget, which caps get-up power peaks.
    w_power_track: float = 0.0
    w_power_getup: float = 0.0
    power_budget_w: float = 1000.0
    w_power_excess: float = 0.0


class MDP:
    num_joints = NUM_J
    context_dim = XI_DIM
    obs_dim = OBS_DIM
    goal_frame_dim = GOAL_FRAME_DIM
    max_step_reward = MAX_STEP_REWARD
    # set by the command term: recovery task on, and whether the actor sees the get-up reference in R/X
    recovery_enabled = False
    visible_recovery = False

    def __init__(
        self,
        kin: G1Kinematics,
        motion: MotionLib,
        default_q: torch.Tensor,
        cfg: RewardCfg | None = None,
    ):
        if default_q.shape != (NUM_J,):
            raise ValueError(
                f"SuperMimic default_q must have shape {(NUM_J,)}, got {default_q.shape}"
            )
        self.kin = kin
        self.motion = motion
        self.cfg = RewardCfg() if cfg is None else cfg
        self.default_q = default_q
        middle = (kin.q_lo + kin.q_hi) / 2
        half_range = (kin.q_hi - kin.q_lo) / 2
        self.soft_lo = middle - half_range * self.cfg.soft_limit_factor
        self.soft_hi = middle + half_range * self.cfg.soft_limit_factor
        device = default_q.device
        motors = [motor_of(name) for name in G1_JOINT_NAMES]
        self.kp = torch.tensor([_kp(armature) for _, _, armature in motors], device=device)
        self.kd = torch.tensor([_kd(armature) for _, _, armature in motors], device=device)
        self.tau_max = torch.tensor([effort for effort, _, _ in motors], device=device)
        self.action_alpha = torch.tensor([action_scale(name) for name in G1_JOINT_NAMES], device=device)
        self.obs_noise = OBS_NOISE.to(device)
        self.obs_scale = OBS_SCALE.to(device)

    def obs(
        self,
        state: State,
        previous_action: torch.Tensor,
        context: torch.Tensor,
        frames: torch.Tensor,
    ) -> torch.Tensor:
        """Return the 99D noise-free proprioceptive observation."""
        _, rotation, _, angular_velocity, joint_pos, joint_vel = state
        rotation_t = rotation.transpose(-1, -2)
        default_offset = context[..., 1:30]
        gravity = -rotation[..., 2, :]
        relative_rotation = mat_to_6d(rotation_t @ self.motion.root_R[frames])
        return torch.cat(
            (
                joint_pos - self.default_q - default_offset,
                joint_vel,
                (rotation_t @ angular_velocity.unsqueeze(-1)).squeeze(-1),
                gravity,
                previous_action,
                relative_rotation,
            ),
            -1,
        )

    def add_noise(self, obs: torch.Tensor) -> torch.Tensor:
        return obs + (2 * torch.rand_like(obs) - 1) * self.obs_noise

    def goal(self, frames: torch.Tensor, num_frames: int) -> torch.Tensor:
        return self.motion.goal(frames, num_frames)

    @overload
    def reward(
        self,
        state: State,
        frames: torch.Tensor,
        action: torch.Tensor,
        previous_action: torch.Tensor,
        terms: Literal[False] = False,
    ) -> torch.Tensor: ...

    @overload
    def reward(
        self,
        state: State,
        frames: torch.Tensor,
        action: torch.Tensor,
        previous_action: torch.Tensor,
        terms: Literal[True],
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]: ...

    def kernels(
        self,
        state: State,
        body: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        ref: Reference,
        dxy: torch.Tensor | None = None,
        heading_invariant: bool = False,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Sum of the six tracking kernels (without dt) of a state against reference frames.

        ``dxy`` shifts the reference root xy (command re-anchoring after a recovery). ``heading_invariant``
        gives the get-up kernel: body velocities and root orientation yaw-aligned to the robot, and root
        height instead of root position.
        """
        cfg = self.cfg
        position, rotation = state[0], state[1]
        body_p, body_R, body_v, body_w = body
        ref_p, ref_R = ref.root_p, ref.root_R
        delta_rotation = yaw_mat(rotation @ ref_R.transpose(-1, -2))
        anchor = torch.cat((position[..., :2], ref_p[..., 2:3]), -1)
        ref_body_p = anchor.unsqueeze(-2) + (
            delta_rotation.unsqueeze(-3)
            @ (ref.body_p - ref_p.unsqueeze(-2)).unsqueeze(-1)
        ).squeeze(-1)
        ref_body_R = delta_rotation.unsqueeze(-3) @ ref.body_R
        error_pos = ((ref_body_p - body_p) ** 2).sum(-1).mean(-1)
        error_ori = rot_angle_sq(ref_body_R, body_R).mean(-1)
        if heading_invariant:
            ref_body_v = (delta_rotation.unsqueeze(-3) @ ref.body_v.unsqueeze(-1)).squeeze(-1)
            ref_body_w = (delta_rotation.unsqueeze(-3) @ ref.body_w.unsqueeze(-1)).squeeze(-1)
            error_root_pos = (ref_p[..., 2] - position[..., 2]) ** 2
            error_root_ori = rot_angle_sq(delta_rotation @ ref_R, rotation)
        else:
            ref_body_v, ref_body_w = ref.body_v, ref.body_w
            if dxy is not None:
                ref_p = ref_p + torch.cat((dxy, torch.zeros_like(dxy[..., :1])), -1)
            error_root_pos = ((ref_p - position) ** 2).sum(-1)
            error_root_ori = rot_angle_sq(ref_R, rotation)
        error_linvel = ((ref_body_v - body_v) ** 2).sum(-1).mean(-1)
        error_angvel = ((ref_body_w - body_w) ** 2).sum(-1).mean(-1)
        tracking = (
            torch.exp(-error_pos / cfg.body_pos_std**2)
            + torch.exp(-error_ori / cfg.body_ori_std**2)
            + torch.exp(-error_linvel / cfg.body_linvel_std**2)
            + torch.exp(-error_angvel / cfg.body_angvel_std**2)
            + 0.5 * torch.exp(-error_root_pos / cfg.root_pos_std**2)
            + 0.5 * torch.exp(-error_root_ori / cfg.root_ori_std**2)
        )
        return tracking, {
            "e_body_pos": error_pos,
            "e_body_ori": error_ori,
            "e_root_pos": error_root_pos,
        }

    def joint_power(self, state: State, action: torch.Tensor) -> torch.Tensor:
        """Mechanical power sum_j |tau_j qd_j| (W) of the PD law (BeyondMimic gains) at ``state`` for ``action``."""
        joint_pos, joint_vel = state[4], state[5]
        target = self.default_q + self.action_alpha * action
        torque = torch.clamp(self.kp * (target - joint_pos) - self.kd * joint_vel, -self.tau_max, self.tau_max)
        return (torque * joint_vel).abs().sum(-1)

    def power_penalty(self, state: State, action: torch.Tensor, getup: torch.Tensor | None) -> torch.Tensor | float:
        """Power-limit terms (not dt-weighted); ``getup`` marks R/X steps (None: the task-off reward, T weights)."""
        cfg = self.cfg
        if cfg.w_power_track == 0 and cfg.w_power_getup == 0 and cfg.w_power_excess == 0:
            return 0.0
        power = self.joint_power(state, action)
        if getup is None:
            return cfg.w_power_track * power
        excess = torch.relu(power - cfg.power_budget_w) / cfg.power_budget_w
        getup_terms = cfg.w_power_getup * power + cfg.w_power_excess * excess**2
        return torch.where(getup, getup_terms, cfg.w_power_track * power)

    def regularizers(
        self, action: torch.Tensor, previous_action: torch.Tensor, joint_pos: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        action_rate = ((action - previous_action) ** 2).sum(-1)
        joint_limit = (
            torch.relu(joint_pos - self.soft_hi) + torch.relu(self.soft_lo - joint_pos)
        ).sum(-1)
        return action_rate, joint_limit

    def reward(
        self,
        state: State,
        frames: torch.Tensor,
        action: torch.Tensor,
        previous_action: torch.Tensor,
        terms: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Compare a state with its reference and return the dt-weighted reward."""
        cfg = self.cfg
        body = self.kin.forward(*state)
        tracking, errors = self.kernels(state, body, self.motion.reference(frames))
        action_rate, joint_limit = self.regularizers(action, previous_action, state[4])
        reward = (
            tracking
            + cfg.w_action_rate * action_rate
            + cfg.w_joint_limit * joint_limit
            + self.power_penalty(state, action, None)
        ) * CONTROL_DT
        if terms:
            return reward, {
                "track": tracking * CONTROL_DT,
                **errors,
                "action_rate": action_rate,
                "joint_limit": joint_limit,
            }
        return reward

    def task_reward(
        self,
        state: State,
        task: Task,
        action: torch.Tensor,
        previous_action: torch.Tensor,
    ) -> torch.Tensor:
        """dt-weighted reward of ``state`` under the stepped task state."""
        cfg = self.cfg
        body = self.kin.forward(*state)
        command, _ = self.kernels(state, body, self.motion.reference(task.f), dxy=task.dxy)
        get_up, _ = self.kernels(state, body, self.motion.reference(task.g), heading_invariant=True)
        alpha = task.m.to(command.dtype) / TRANSITION_STEPS
        value = torch.where(
            task.regime == REGIME_T,
            command,
            torch.where(
                task.regime == REGIME_R,
                GETUP_WEIGHT * get_up,
                (1 - alpha) * GETUP_WEIGHT * get_up + alpha * command,
            ),
        )
        action_rate, joint_limit = self.regularizers(action, previous_action, state[4])
        power = self.power_penalty(state, action, task.regime != REGIME_T)
        return (value + cfg.w_action_rate * action_rate + cfg.w_joint_limit * joint_limit + power) * CONTROL_DT

    def termination(self, state: State, frames: torch.Tensor) -> torch.Tensor:
        """Return hard termination from root height and tilt deviations."""
        position, rotation = state[0], state[1]
        ref_p, ref_R = self.motion.root_p[frames], self.motion.root_R[frames]
        error_height = (ref_p[..., 2] - position[..., 2]).abs()
        error_tilt = (ref_R[..., 2, 2] - rotation[..., 2, 2]).abs()
        return (error_height > self.cfg.term_height) | (error_tilt > self.cfg.term_tilt)

    def soft_termination(
        self,
        state: State,
        frames: torch.Tensor,
        height_temperature: float = 0.02,
        tilt_temperature: float = 0.04,
    ) -> torch.Tensor:
        """Return the differentiable imagined-rollout termination probability."""
        position, rotation = state[0], state[1]
        ref_p, ref_R = self.motion.root_p[frames], self.motion.root_R[frames]
        error_height = (ref_p[..., 2] - position[..., 2]).abs()
        error_tilt = (ref_R[..., 2, 2] - rotation[..., 2, 2]).abs()
        alive = (1 - torch.sigmoid((error_height - self.cfg.term_height) / height_temperature)) * (
            1 - torch.sigmoid((error_tilt - self.cfg.term_tilt) / tilt_temperature)
        )
        return 1 - alive

    def critic_features(
        self,
        state: State,
        frames: torch.Tensor,
        normalized_context: torch.Tensor,
    ) -> torch.Tensor:
        """Return invariant state, goal errors, and normalized simulation context."""
        motion = self.motion
        position, rotation, linear_velocity, angular_velocity, joint_pos, joint_vel = state
        heading_t = yaw_mat(rotation).transpose(-1, -2)
        ref = motion.reference(frames)
        ref_p, ref_R = ref.root_p, ref.root_R
        body_p = self.kin.forward(
            position,
            rotation,
            linear_velocity,
            angular_velocity,
            joint_pos,
            joint_vel,
        )[0]
        delta_rotation = yaw_mat(rotation @ ref_R.transpose(-1, -2))
        anchor = torch.cat((position[..., :2], ref_p[..., 2:3]), -1)
        ref_body_p = anchor.unsqueeze(-2) + (
            delta_rotation.unsqueeze(-3)
            @ (ref.body_p - ref_p.unsqueeze(-2)).unsqueeze(-1)
        ).squeeze(-1)
        body_error = (
            (heading_t.unsqueeze(-3) @ (ref_body_p - body_p).unsqueeze(-1)).squeeze(-1).flatten(-2)
        )
        root_error = (heading_t @ (ref_p - position).unsqueeze(-1)).squeeze(-1)
        relative_rotation = mat_to_6d(rotation.transpose(-1, -2) @ ref_R)
        return torch.cat(
            (
                invariant_features(state),
                ref.q - joint_pos,
                body_error,
                root_error,
                relative_rotation,
                normalized_context,
            ),
            -1,
        )

    def view_frames(self, task: Task) -> torch.Tensor:
        """Frames of the actor's observation and goal: the command, or the get-up frame in R/X if visible."""
        if not self.visible_recovery:
            return task.f
        return torch.where(task.regime == REGIME_T, task.f, task.g)

    def task_critic_features(
        self,
        state: State,
        task: Task,
        normalized_context: torch.Tensor,
        goal_frames: int,
    ) -> torch.Tensor:
        """Critic features with the recovery task; upstream's features when it is off."""
        features = self.critic_features(state, task.f, normalized_context)
        if not self.recovery_enabled:
            return features
        tracking = (task.regime == REGIME_T).unsqueeze(-1)
        getup = self.critic_features(state, task.g, normalized_context)[..., INV_DIM : INV_DIM + GETUP_ERR_DIM]
        getup_goal = self.motion.goal(task.g, goal_frames)
        one_hot = torch.nn.functional.one_hot(task.regime, 3).to(features.dtype)
        scalars = torch.stack(
            (
                task.m.to(features.dtype) / TRANSITION_STEPS,
                task.n_err.to(features.dtype) / PERSIST_STEPS,
                (task.g_end - task.g).to(features.dtype) / 100.0,
            ),
            -1,
        )
        hidden = torch.cat((getup, getup_goal), -1).masked_fill(tracking, 0.0)
        return torch.cat((features, hidden, one_hot, scalars.masked_fill(tracking, 0.0)), -1)

    def normalize_context(self, context: torch.Tensor) -> torch.Tensor:
        parts = [(context[..., :1] - 0.75) / 0.45, context[..., 1:30] / 0.01, context[..., 30:33] / 0.05]
        if context.shape[-1] > XI_DIM:  # SONIC-style mass scales, U[0.8, 1.5] by default
            parts.append((context[..., XI_SONIC_MASS] - 1.15) / 0.35)
        return torch.cat(parts, -1)

    def valid_imagination_start(self, frames: torch.Tensor, horizon: int) -> torch.Tensor:
        clip_end = self.motion.clip_end[self.motion.clip_id[frames]]
        return frames + horizon <= clip_end

    def ref_state(self, frames: torch.Tensor) -> State:
        return self.motion.ref_state(frames)

    def clip_info(self, frames: torch.Tensor) -> dict[str, torch.Tensor]:
        """Return owning clip, its inclusive bounds, and the frame's one-second bin."""
        clips = self.motion.clip_id[frames]
        return {
            "clip_id": clips,
            "clip_start": self.motion.clip_start[clips],
            "clip_end": self.motion.clip_end[clips],
            "frame_bin": self.motion.frame_bin[frames],
        }
