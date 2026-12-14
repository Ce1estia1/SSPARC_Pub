# New file, not part of Uni-SuperMimic b052447; see src/controller/UPSTREAM.md.
"""CPU MuJoCo evaluation harness for G1 SuperMimic policies.

Every protocol runs the policy in plain CPU MuJoCo on the training scene with the evaluation context (robot and
ground friction 1.0, no joint offsets, no torso CoM shift, no observation or action noise) and never resets on
SuperMimic's termination test, so falls and get-ups can be observed. The observation, goal, reward and
termination come from the training MDP; the state is read after every control step from the final generalized
state, as the training backend does.

Protocols:

- ``tracking``: every clip once from its first frame (as ``evaluate.py``): normalized return counted until the
  termination test first fires, failed clips, world MPJPE and HI-MPJPE (reference bodies anchored at the robot's
  root xy and yaw, as in the reward) over the 14 tracked bodies, averaged over the steps before termination.
- ``push``: StableMimic-style torso pushes: trials split evenly over front/back/left/right (robot heading frame),
  one force of U[force_lo, force_hi] N for 0.2 s on ``torso_link`` at U[2, 4] s, horizon 20 s; the command is a
  held standing pose (``--command held``) or a walking clip that keeps advancing (``--command advancing``). A fall
  is pelvis height < 0.5 m or tilt > 60 deg. Fall rate and recovery rate (upright again and kept for 2 s) are
  reported separately, plus post-fall measures over the 3 s after the fall (limb speed P95, limb path, joint speed
  P95, torque P95, positive mechanical energy) and, after a recovery, the resumption time (HI-MPJPE back within
  its pre-push P95 for 0.5 s) and the heading error over the following 1 s.
- ``fallen``: starts from lying frames of the ``fallAndGetUp*`` clips (zero velocity, lifted out of the floor)
  with a held standing command; reports the get-up rate and time.
- ``getup``: the recovery task's own evaluation: starts drawn like training recovery resets (a
  frame of a get-up segment before the reference stands, plus the training reset noise, lifted out of the floor),
  the phase machine of ``task.py`` run on the simulated state, the actor seeing the get-up frames in R/X with
  ``--mode visible`` (S2b) or only the command with ``--mode hidden`` (S3); command = held stand or advancing walk.
  Reports the share that stand up (reach X), the time to stand, completed hand-backs (reach T), falls in the 3 s after
  the hand-back, persistence ends, and HI-MPJPE to the command after the hand-back.

In this release, ``src/controller/tracker.py`` and ``scripts/interactive.py`` use ``BatchSim`` and ``Runner``. The protocols above
need the training motion data, which is not included; with it, run from ``src/controller/``:
``python -m unisupermimic.tasks.motion_tracking.g1.supermimic.harness --ckpt <ckpt> --protocol push --out <dir>``.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path

import mujoco
import numpy as np
import torch

from unisupermimic.rl.algos.supermimic import networks
from unisupermimic.rl.algos.supermimic.geometry import mat_to_quat, yaw_mat

from .kinematics import G1Kinematics
from .mdp import MAX_STEP_REWARD, MDP, XI_DIM
from .motion import CONTROL_DT, MotionLib
from .robot import G1_JOINT_NAMES, _kd, _kp, action_scale, default_joint_pos_list, motor_of
from .task import GETUP_TAIL, REGIME_R, REGIME_T, REGIME_X, Task, getup_segments, step_task

PACKAGE = Path(__file__).resolve().parents[4]
ASSETS = PACKAGE / "assets"
SCENE_XML = ASSETS / "robots" / "g1" / "scene_supermimic.xml"
ROBOT_XML = ASSETS / "robots" / "g1" / "supermimic.xml"
MOTION_DIR = ASSETS / "motions" / "g1" / "lafan1_supermimic"
SIM_DT = 0.005
DECIMATION = round(CONTROL_DT / SIM_DT)
FALL_HEIGHT = 0.5
FALL_TILT_DEG = 60.0
UPRIGHT_HOLD_S = 2.0
POST_FALL_S = 3.0
PUSH_S = 0.2
RESUME_HOLD_S = 0.5
HEADING_WINDOW_S = 1.0
LIMB_BODIES = ("left_wrist_yaw_link", "right_wrist_yaw_link", "left_ankle_roll_link", "right_ankle_roll_link")
DIRECTIONS = {"front": (1.0, 0.0), "back": (-1.0, 0.0), "left": (0.0, 1.0), "right": (0.0, -1.0)}


def steps(seconds: float) -> int:
    return round(seconds / CONTROL_DT)


# Evaluation under a fixed sim2real context: ``--perturb hard``, ``--perturb mid`` or
# ``latency=..,kp=..,kd=..,effort=..,knee=..,mass=..``. The same for every environment and joint: action latency in s,
# PD gain / effort / mass scales, torque-speed knee as a fraction of the no-load speed. The released controller was not
# trained with them; ``perturbed_target`` below applies one value to all joint groups, and the gains, force ranges and
# masses are scaled in the model.
PERTURB_PRESETS = {
    "hard": "latency=0.02,kp=0.85,kd=0.85,effort=0.85,knee=0.5,mass=1.1",
    "mid": "latency=0.01,kp=0.85,kd=0.85,effort=0.95,knee=0.7,mass=1.1",
}
PERTURB_KEYS = ("latency", "kp", "kd", "effort", "knee", "mass")


def parse_perturb(text: str | None) -> dict[str, float] | None:
    if not text:
        return None
    text = PERTURB_PRESETS.get(text, text)
    values = {"latency": 0.0, "kp": 1.0, "kd": 1.0, "effort": 1.0, "knee": 1.0, "mass": 1.0}
    for item in text.split(","):
        key, _, value = item.partition("=")
        if key.strip() not in PERTURB_KEYS:
            raise ValueError(f"unknown perturbation {key!r}; use {PERTURB_KEYS}")
        values[key.strip()] = float(value)
    return values


def perturbed_target(
    target: torch.Tensor,
    target_prev: torch.Tensor,
    joint_pos: torch.Tensor,
    joint_vel: torch.Tensor,
    perturb: dict[str, float],
    kp: torch.Tensor,
    kd: torch.Tensor,
    effort: torch.Tensor,
    v_lim: torch.Tensor,
) -> torch.Tensor:
    """Joint targets after action latency and the velocity-dependent torque limit, once per control step.

    Latency: the target is blended from the previous one by the latency's share of the control step. Torque limit:
    tau_lim = effort_scale * effort while |qd| <= knee * v_lim, then linearly down to 0 at v_lim; the target is clamped
    so that the PD torque at the current state, kp' (target - q) - kd' qd with the scaled gains, stays within +-tau_lim.
    """
    latency = perturb["latency"] / CONTROL_DT
    blended = target_prev + (1.0 - latency) * (target - target_prev)
    kp_e, kd_e = kp * perturb["kp"], kd * perturb["kd"]
    knee = perturb["knee"] * v_lim
    share = ((v_lim - joint_vel.abs()) / (v_lim - knee).clamp(min=1e-3)).clamp(0.0, 1.0)
    tau_lim = effort * perturb["effort"] * share
    damping = kd_e * joint_vel
    low = joint_pos + (damping - tau_lim) / kp_e
    high = joint_pos + (damping + tau_lim) / kp_e
    return torch.minimum(torch.maximum(blended, low), high)


class BatchSim:
    """N independent CPU MuJoCo copies of the training scene."""

    def __init__(self, scene_xml: Path, num_envs: int):
        self.model = mujoco.MjModel.from_xml_path(str(scene_xml))  # pyright: ignore[reportAttributeAccessIssue]
        model = self.model
        if not math.isclose(model.opt.timestep, SIM_DT, abs_tol=1e-9):
            raise ValueError(f"{scene_xml}: timestep {model.opt.timestep}, expected {SIM_DT}")
        model.geom_friction[:, 0] = 1.0  # evaluation context: robot geoms and ground at friction 1.0
        self.data = [mujoco.MjData(model) for _ in range(num_envs)]  # pyright: ignore[reportAttributeAccessIssue]

        def body(name: str) -> int:
            index = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)  # pyright: ignore[reportAttributeAccessIssue]
            if index < 0:
                raise KeyError(f"body {name} not in {scene_xml}")
            return index

        self.pelvis, self.torso = body("pelvis"), body("torso_link")
        self.limbs = [body(name) for name in LIMB_BODIES]
        joints = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in G1_JOINT_NAMES]  # pyright: ignore[reportAttributeAccessIssue]
        if min(joints) < 0:
            raise KeyError("a G1 joint is missing from the scene")
        self.qadr = np.array([model.jnt_qposadr[j] for j in joints])
        self.vadr = np.array([model.jnt_dofadr[j] for j in joints])
        by_joint = {int(model.actuator_trnid[a, 0]): a for a in range(model.nu)}
        self.act = np.array([by_joint[j] for j in joints])

    def set_state(self, env: int, p, rotation, v, w, q, qd) -> None:
        data = self.data[env]
        mujoco.mj_resetData(self.model, data)  # pyright: ignore[reportAttributeAccessIssue]
        rotation = np.asarray(rotation, dtype=np.float64)
        data.qpos[0:3] = p
        data.qpos[3:7] = mat_to_quat(torch.as_tensor(rotation)).numpy()
        data.qpos[self.qadr] = q
        data.qvel[0:3] = v
        data.qvel[3:6] = rotation.T @ np.asarray(w, dtype=np.float64)
        data.qvel[self.vadr] = qd
        mujoco.mj_forward(self.model, data)  # pyright: ignore[reportAttributeAccessIssue]

    def lift_out_of_floor(self, env: int, clearance: float = 0.005) -> None:
        data = self.data[env]
        depth = min((data.contact[i].dist for i in range(data.ncon)), default=0.0)
        if depth < 0:
            data.qpos[2] += -depth + clearance
            mujoco.mj_forward(self.model, data)  # pyright: ignore[reportAttributeAccessIssue]

    def step(self, env: int, ctrl: np.ndarray, torso_force: np.ndarray | None) -> None:
        data = self.data[env]
        data.ctrl[self.act] = ctrl
        data.xfrc_applied[self.torso, :3] = 0.0 if torso_force is None else torso_force
        for _ in range(DECIMATION):
            mujoco.mj_step(self.model, data)  # pyright: ignore[reportAttributeAccessIssue]
        data.xfrc_applied[self.torso, :3] = 0.0
        mujoco.mj_forward(self.model, data)  # pyright: ignore[reportAttributeAccessIssue]

    def read(self, envs: list[int]) -> dict[str, np.ndarray]:
        out: dict[str, list] = {k: [] for k in ("p", "R", "v", "w", "q", "qd", "tau", "limb_p")}
        velocity = np.zeros(6)
        for env in envs:
            data = self.data[env]
            mujoco.mj_objectVelocity(  # pyright: ignore[reportAttributeAccessIssue]
                self.model, data, mujoco.mjtObj.mjOBJ_XBODY, self.pelvis, velocity, 0  # pyright: ignore[reportAttributeAccessIssue]
            )
            out["p"].append(data.xpos[self.pelvis].copy())
            out["R"].append(data.xmat[self.pelvis].reshape(3, 3).copy())
            out["w"].append(velocity[:3].copy())
            out["v"].append(velocity[3:].copy())
            out["q"].append(data.qpos[self.qadr].copy())
            out["qd"].append(data.qvel[self.vadr].copy())
            out["tau"].append(data.actuator_force[self.act].copy())
            out["limb_p"].append(data.xpos[self.limbs].copy())
        return {k: np.asarray(v) for k, v in out.items()}


class Runner:
    """Policy and MDP glue for a batch of environments, mirroring the training observation pipeline."""

    perturb: dict[str, float] | None = None  # set by main() from --perturb

    def __init__(self, ckpt: Path, motion: MotionLib, kin: G1Kinematics, num_envs: int, device: torch.device):
        self.device = device
        self.motion = motion
        self.kin = kin
        self.num_envs = num_envs
        self.default_q = torch.tensor(default_joint_pos_list(), dtype=torch.float32, device=device)
        self.mdp = MDP(kin, motion, self.default_q)
        self.alpha = torch.tensor([action_scale(n) for n in G1_JOINT_NAMES], dtype=torch.float32, device=device)
        checkpoint = torch.load(ckpt, map_location=device, weights_only=False)
        args = checkpoint["args"]
        self.goal_frames, self.hist = int(args["goal_frames"]), int(args["hist"])
        motion.goal_stride = int(args.get("goal_stride", 1))
        use_bf16 = args.get("amp", "none") == "bf16" and device.type == "cuda"
        networks.AMP_DTYPE = torch.bfloat16 if use_bf16 else None
        hidden = args.get("test_hidden_dims") or args["policy_hidden"]
        policy_args = dict(hist=self.hist, z_dim=int(args["z_dim"]), num_joints=self.mdp.num_joints, hidden=tuple(hidden))
        if args.get("moe"):  # two-expert actor: the gate fuses the experts exactly as in training
            self.policy = networks.MoEPolicy(
                self.mdp.obs_dim, self.mdp.goal_frame_dim * self.goal_frames, **policy_args,
                gate_hidden=tuple(args["gate_hidden"]), gate_frames=int(args["gate_frames"]),
            ).to(device)
        else:
            self.policy = networks.Policy(self.mdp.obs_dim, self.mdp.goal_frame_dim * self.goal_frames, **policy_args).to(device)
        self.policy.load_state_dict(checkpoint["pi"])
        self.policy.eval()
        self.sim = BatchSim(SCENE_XML, num_envs)
        self.xi = torch.zeros((num_envs, XI_DIM), device=device)
        self.xi[:, 0] = 1.0
        self.a_prev = torch.zeros((num_envs, self.mdp.num_joints), device=device)
        self.history = torch.zeros((num_envs, self.hist, self.mdp.obs_dim), device=device)
        self.fresh = torch.ones(num_envs, dtype=torch.bool, device=device)
        if self.perturb is not None:
            self._apply_perturb(num_envs, device)

    def _apply_perturb(self, num_envs: int, device: torch.device) -> None:
        p = self.perturb
        assert p is not None
        model = self.sim.model
        for a in self.sim.act:
            model.actuator_gainprm[a, 0] *= p["kp"]
            model.actuator_biasprm[a, 1] *= p["kp"]
            model.actuator_biasprm[a, 2] *= p["kd"]
            model.actuator_forcerange[a] *= p["effort"]
        model.body_mass[1:] *= p["mass"]
        model.body_inertia[1:] *= p["mass"]
        motors = [motor_of(name) for name in G1_JOINT_NAMES]
        self.dr_kp = torch.tensor([_kp(a) for _, _, a in motors], device=device)
        self.dr_kd = torch.tensor([_kd(a) for _, _, a in motors], device=device)
        self.dr_effort = torch.tensor([e for e, _, _ in motors], device=device)
        self.dr_v_lim = torch.tensor([v for _, v, _ in motors], device=device)
        self.target_prev = torch.zeros((num_envs, self.mdp.num_joints), device=device)
        self.target_fresh = torch.ones(num_envs, dtype=torch.bool, device=device)

    def tensor_state(self, raw: dict[str, np.ndarray]):
        def to(x: np.ndarray) -> torch.Tensor:
            return torch.as_tensor(x, dtype=torch.float32, device=self.device)

        return (to(raw["p"]), to(raw["R"]), to(raw["v"]), to(raw["w"]), to(raw["q"]), to(raw["qd"]))

    def reset(self, frames: torch.Tensor, lift: bool = False, zero_velocity: bool = False) -> None:
        p, rotation, v, w, q, qd = (x.cpu().numpy() for x in self.motion.ref_state(frames))
        q = np.clip(q, self.kin.q_lo.cpu().numpy(), self.kin.q_hi.cpu().numpy())
        for env in range(len(frames)):
            if zero_velocity:
                self.sim.set_state(env, p[env], rotation[env], np.zeros(3), np.zeros(3), q[env], np.zeros(29))
            else:
                self.sim.set_state(env, p[env], rotation[env], v[env], w[env], q[env], qd[env])
            if lift:
                self.sim.lift_out_of_floor(env)
        self.a_prev.zero_()
        self.history.zero_()
        self.fresh.fill_(True)
        if self.perturb is not None:
            self.target_fresh.fill_(True)

    @torch.inference_mode()
    def step(
        self, envs: list[int], frames: torch.Tensor, forces: dict[int, np.ndarray] | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Act on the command frames, step the physics; returns (action, previous action)."""
        index = torch.as_tensor(envs, device=self.device)
        state = self.tensor_state(self.sim.read(envs))
        obs = self.mdp.obs(state, self.a_prev[index], self.xi[index], frames)
        history = torch.cat((self.history[index, 1:], obs.unsqueeze(1)), dim=1)
        fresh = self.fresh[index]
        history[fresh] = obs[fresh].unsqueeze(1).repeat(1, self.hist, 1)
        self.history[index] = history
        self.fresh[index] = False
        action = self.policy(history, self.mdp.goal(frames, self.goal_frames)).float()
        previous = self.a_prev[index].clone()
        target = self.default_q + self.alpha * action
        if self.perturb is not None:
            prior = torch.where(self.target_fresh[index].unsqueeze(-1), target, self.target_prev[index])
            self.target_prev[index] = target
            self.target_fresh[index] = False
            target = perturbed_target(
                target, prior, state[4], state[5], self.perturb, self.dr_kp, self.dr_kd, self.dr_effort, self.dr_v_lim
            )
        target = target.cpu().numpy()
        for row, env in enumerate(envs):
            self.sim.step(env, target[row], None if forces is None else forces.get(env))
        self.a_prev[index] = action
        return action, previous

    def body_errors(self, state, frames: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """World MPJPE and HI-MPJPE (m) of the tracked bodies against the given reference frames."""
        position, rotation = state[0], state[1]
        body_p = self.kin.forward(*state)[0]
        ref_p, ref_R = self.motion.root_p[frames], self.motion.root_R[frames]
        world = (self.motion.body_p[frames] - body_p).norm(dim=-1).mean(-1)
        delta = yaw_mat(rotation @ ref_R.transpose(-1, -2))
        anchor = torch.cat((position[..., :2], ref_p[..., 2:3]), -1)
        anchored = anchor.unsqueeze(-2) + (
            delta.unsqueeze(-3) @ (self.motion.body_p[frames] - ref_p.unsqueeze(-2)).unsqueeze(-1)
        ).squeeze(-1)
        return world, (anchored - body_p).norm(dim=-1).mean(-1)


def tilt_deg(rotation: np.ndarray) -> np.ndarray:
    return np.degrees(np.arccos(np.clip(rotation[..., 2, 2], -1.0, 1.0)))


def yaw_of(rotation: np.ndarray) -> np.ndarray:
    return np.arctan2(rotation[..., 1, 0], rotation[..., 0, 0])


def wrap(angle: np.ndarray) -> np.ndarray:
    return (angle + np.pi) % (2 * np.pi) - np.pi


def lafan_files(motion_dir: Path, prefix: str = "") -> list[str]:
    files = sorted(str(p) for p in motion_dir.glob(f"{prefix}*.csv"))
    if not files:
        raise FileNotFoundError(f"no {prefix}*.csv under {motion_dir}")
    return files


def write_stand_clip(source: MotionLib, path: Path, seconds: float = 30.0) -> dict:
    """A static standing reference from the stillest upright library frame (yaw removed, root xy at 0)."""
    ref = source.reference(torch.arange(source.num_frames, device=source.device), bodies=False)
    upright = (ref.root_R[:, 2, 2] > 0.98) & (ref.root_p[:, 2] > 0.7)
    stillness = (ref.qd**2).sum(-1) + (ref.root_v**2).sum(-1) + (ref.root_w**2).sum(-1)
    stillness = torch.where(upright, stillness, torch.full_like(stillness, float("inf")))
    frame = int(stillness.argmin())
    rotation = ref.root_R[frame]
    tilt_only = yaw_mat(rotation).transpose(-1, -2) @ rotation
    wxyz = mat_to_quat(tilt_only).tolist()
    row = [0.0, 0.0, float(ref.root_p[frame, 2]), wxyz[1], wxyz[2], wxyz[3], wxyz[0], *ref.q[frame].tolist()]
    path.parent.mkdir(parents=True, exist_ok=True)
    clip = source.names[int(source.clip_id[frame])]
    with open(path, "w", newline="", encoding="utf-8") as stream:
        stream.write(f"# static stand from {clip}, 50 Hz library frame {frame}\n")
        writer = csv.writer(stream)
        for _ in range(int(seconds * 30) + 1):
            writer.writerow([f"{x:.7f}" for x in row])
    return {"source_clip": clip, "library_frame": frame, "root_z": row[2]}


def p95(x: np.ndarray) -> float:
    return float(np.percentile(x, 95)) if x.size else float("nan")


def run_tracking(args, device: torch.device) -> dict:
    kin = G1Kinematics(str(ROBOT_XML), device)
    motion = MotionLib(lafan_files(args.motion_dir), kin, device)
    n = len(motion.names)
    runner = Runner(args.ckpt, motion, kin, n, device)
    runner.reset(motion.clip_start.clone())
    frames = motion.clip_start.clone()
    alive = torch.ones(n, dtype=torch.bool, device=device)
    finished = torch.zeros(n, dtype=torch.bool, device=device)
    ret, err_w, err_hi, count = (torch.zeros(n, device=device) for _ in range(4))
    while not bool(finished.all()):
        envs = (~finished).nonzero().flatten().tolist()
        index = torch.as_tensor(envs, device=device)
        f = frames[index]
        action, previous = runner.step(envs, f)
        state = runner.tensor_state(runner.sim.read(envs))
        nxt = f + 1
        reward = runner.mdp.reward(state, nxt, action, previous)
        world, hi = runner.body_errors(state, nxt)
        live = alive[index]
        ret[index] += torch.where(live, reward, 0.0)
        err_w[index] += torch.where(live, world, 0.0)
        err_hi[index] += torch.where(live, hi, 0.0)
        count[index] += live.float()
        terminated = runner.mdp.termination(state, nxt)
        alive[index] = live & ~terminated
        frames[index] = nxt
        finished[index] = (nxt >= motion.clip_end[motion.clip_id[nxt]]) | ~alive[index]
    max_ret = (motion.clip_len - 1).float() * MAX_STEP_REWARD
    norm = ret / max_ret
    per_clip = {
        name: {
            "norm_return": float(norm[i]),
            "failed": bool(~alive[i]),
            "steps": int(count[i]),
            "fail_time_s": float(count[i] * CONTROL_DT) if not bool(alive[i]) else None,
            "mpjpe_mm": float(err_w[i] / count[i].clamp(min=1) * 1000),
            "hi_mpjpe_mm": float(err_hi[i] / count[i].clamp(min=1) * 1000),
        }
        for i, name in enumerate(motion.names)
    }
    return {
        "norm_return": float(norm.mean()),
        "norm_return_framew": float(ret.sum() / max_ret.sum()),
        "n_failed": int((~alive).sum()),
        "failed": [motion.names[i] for i in (~alive).nonzero().flatten().tolist()],
        "mpjpe_mm": float(np.mean([c["mpjpe_mm"] for c in per_clip.values()])),
        "hi_mpjpe_mm": float(np.mean([c["hi_mpjpe_mm"] for c in per_clip.values()])),
        "per_clip": per_clip,
    }


def episode_measures(log: dict[str, np.ndarray], push_start: int | None) -> dict:
    """Fall, recovery, post-fall and resumption measures of one trial from its per-step log."""
    height, tilt = log["height"], log["tilt"]
    fallen = (height < FALL_HEIGHT) | (tilt > FALL_TILT_DEG)
    first = push_start or 0
    fall_steps = np.flatnonzero(fallen[first:])
    result: dict = {"fell": bool(fall_steps.size), "fell_before_push": bool(push_start and fallen[:push_start].any())}
    if not fall_steps.size:
        result["max_tilt_deg"] = float(tilt[first:].max())
        result["min_height_m"] = float(height[first:].min())
        return result
    fall = first + int(fall_steps[0])
    result["fall_time_s"] = (fall - first) * CONTROL_DT
    hold = steps(UPRIGHT_HOLD_S)
    upright = ~fallen
    recovered_at = None
    for t in range(fall, len(upright) - hold + 1):
        if upright[t : t + hold].all():
            recovered_at = t
            break
    result["recovered"] = recovered_at is not None
    window = slice(fall, min(fall + steps(POST_FALL_S), len(height)))
    limb = log["limb_p"][window]
    limb_speed = np.linalg.norm(np.diff(limb, axis=0), axis=-1) / CONTROL_DT if len(limb) > 1 else np.zeros((0, 4))
    result["post_fall"] = {
        "limb_speed_p95_mps": p95(limb_speed),
        "limb_path_m": float(limb_speed.sum() * CONTROL_DT),
        "joint_speed_p95_radps": p95(np.abs(log["qd"][window])),
        "torque_p95_nm": p95(np.abs(log["tau"][window])),
        "positive_energy_j": float(np.clip(log["tau"][window] * log["qd"][window], 0, None).sum() * CONTROL_DT),
    }
    if recovered_at is None:
        return result
    result["recovery_time_s"] = (recovered_at - fall) * CONTROL_DT
    if push_start is not None and push_start >= steps(1.0):
        baseline = log["hi_mpjpe"][push_start - steps(1.0) : push_start]
        threshold = max(p95(baseline), 1e-3)
        good = log["hi_mpjpe"] <= threshold
        resume_hold = steps(RESUME_HOLD_S)
        resumed_at = None
        for t in range(recovered_at, len(good) - resume_hold + 1):
            if good[t : t + resume_hold].all():
                resumed_at = t
                break
        result["resumed"] = resumed_at is not None
        if resumed_at is not None:
            result["resume_time_s"] = (resumed_at - recovered_at) * CONTROL_DT
            heading = log["heading_err"][resumed_at : resumed_at + steps(HEADING_WINDOW_S)]
            result["heading_err_after_resume_deg"] = float(np.degrees(np.abs(heading)).mean())
    return result


def run_trials(runner: Runner, start: torch.Tensor, advancing: bool, horizon: int, push: list[dict] | None) -> list[dict]:
    """Roll out every environment for `horizon` steps with optional pushes; returns per-trial per-step logs."""
    n = len(start)
    envs = list(range(n))
    frames = start.clone()
    clip_end = runner.motion.clip_end[runner.motion.clip_id[start]]
    keys = ("height", "tilt", "hi_mpjpe", "heading_err", "qd", "tau", "limb_p")
    logs: list[dict[str, list]] = [{k: [] for k in keys} for _ in range(n)]
    for t in range(horizon):
        forces = None
        if push is not None:
            forces = {}
            raw = runner.sim.read(envs)
            heading = yaw_of(raw["R"])
            for env, spec in enumerate(push):
                if spec["start"] <= t < spec["start"] + steps(PUSH_S):
                    dx, dy = DIRECTIONS[spec["direction"]]
                    c, s = math.cos(heading[env]), math.sin(heading[env])
                    forces[env] = spec["force_n"] * np.array([c * dx - s * dy, s * dx + c * dy, 0.0])
        runner.step(envs, frames, forces)
        nxt = torch.minimum(frames + 1, clip_end) if advancing else frames
        raw = runner.sim.read(envs)
        state = runner.tensor_state(raw)
        _, hi = runner.body_errors(state, nxt)
        ref_yaw = yaw_of(runner.motion.root_R[nxt].cpu().numpy())
        heading_err = wrap(yaw_of(raw["R"]) - ref_yaw)
        tilt = tilt_deg(raw["R"])
        for env in envs:
            log = logs[env]
            log["height"].append(raw["p"][env, 2])
            log["tilt"].append(tilt[env])
            log["hi_mpjpe"].append(float(hi[env]))
            log["heading_err"].append(heading_err[env])
            log["qd"].append(raw["qd"][env])
            log["tau"].append(raw["tau"][env])
            log["limb_p"].append(raw["limb_p"][env])
        frames = nxt
    return [{k: np.asarray(v) for k, v in log.items()} for log in logs]


def summarize_trials(trials: list[dict]) -> dict:
    fell = [t for t in trials if t["fell"]]
    recovered = [t for t in fell if t.get("recovered")]
    resumed = [t for t in recovered if t.get("resumed")]

    def mean(items: list[dict], *path: str) -> float | None:
        values = []
        for item in items:
            value = item
            for key in path:
                value = value.get(key) if isinstance(value, dict) else None
            if value is not None:
                values.append(value)
        return float(np.mean(values)) if values else None

    return {
        "trials": len(trials),
        "fall_rate": len(fell) / max(len(trials), 1),
        "falls": len(fell),
        "recovery_rate_of_falls": len(recovered) / len(fell) if fell else None,
        "recovered": len(recovered),
        "success_rate": (len(trials) - len(fell) + len(recovered)) / max(len(trials), 1),
        "recovery_time_s_mean": mean(recovered, "recovery_time_s"),
        "resumed": len(resumed),
        "resume_time_s_mean": mean(resumed, "resume_time_s"),
        "heading_err_after_resume_deg_mean": mean(resumed, "heading_err_after_resume_deg"),
        "post_fall_mean": {
            key: mean(fell, "post_fall", key)
            for key in ("limb_speed_p95_mps", "limb_path_m", "joint_speed_p95_radps", "torque_p95_nm", "positive_energy_j")
        },
    }


def run_push(args, device: torch.device) -> dict:
    kin = G1Kinematics(str(ROBOT_XML), device)
    library = MotionLib(lafan_files(args.motion_dir), kin, device)
    stand_info = write_stand_clip(library, args.out / "harness_assets" / "stand.csv")
    walk_files = lafan_files(args.motion_dir, "walk")
    motion = MotionLib([str(args.out / "harness_assets" / "stand.csv"), *walk_files], kin, device)
    rng = np.random.default_rng(args.seed)
    n = args.trials
    horizon = steps(args.horizon_s)
    starts, specs = [], []
    for trial in range(n):
        if args.command == "held":
            starts.append(int(motion.clip_start[0]))
        else:
            clip = int(rng.integers(1, len(motion.names)))
            lo, hi = int(motion.clip_start[clip]), int(motion.clip_end[clip]) - horizon - 1
            starts.append(int(rng.integers(lo, max(hi, lo + 1))))
        specs.append(
            {
                "direction": list(DIRECTIONS)[trial % 4],
                "force_n": float(rng.uniform(args.force_lo, args.force_hi)),
                "start": int(rng.integers(steps(2.0), steps(4.0) + 1)),
            }
        )
    runner = Runner(args.ckpt, motion, kin, n, device)
    start = torch.as_tensor(starts, device=device)
    runner.reset(start)
    logs = run_trials(runner, start, args.command == "advancing", horizon, specs)
    trials = []
    for spec, start_frame, log in zip(specs, starts, logs):
        measures = episode_measures(log, spec["start"])
        trials.append({**spec, "push_time_s": spec["start"] * CONTROL_DT,
                       "command_clip": motion.names[int(motion.clip_id[start_frame])], **measures})
    by_direction = {d: summarize_trials([t for t in trials if t["direction"] == d]) for d in DIRECTIONS}
    return {"stand_reference": stand_info, "summary": summarize_trials(trials), "by_direction": by_direction, "trials": trials}


def run_fallen(args, device: torch.device) -> dict:
    kin = G1Kinematics(str(ROBOT_XML), device)
    library = MotionLib(lafan_files(args.motion_dir), kin, device)
    stand_info = write_stand_clip(library, args.out / "harness_assets" / "stand.csv")
    getup = MotionLib(lafan_files(args.motion_dir, "fallAndGetUp"), kin, device)
    lying = (getup.root_p[:, 2] < 0.3).nonzero().flatten()
    rng = np.random.default_rng(args.seed)
    picks = lying[torch.as_tensor(np.sort(rng.choice(len(lying), size=min(args.trials, len(lying)), replace=False)))]
    stand = MotionLib([str(args.out / "harness_assets" / "stand.csv")], kin, device)
    n = len(picks)
    runner = Runner(args.ckpt, stand, kin, n, device)
    p, rotation, _, _, q, _ = (x.cpu().numpy() for x in getup.ref_state(picks))
    q = np.clip(q, kin.q_lo.cpu().numpy(), kin.q_hi.cpu().numpy())
    for env in range(n):
        position = p[env].copy()
        position[:2] = 0.0
        runner.sim.set_state(env, position, rotation[env], np.zeros(3), np.zeros(3), q[env], np.zeros(29))
        runner.sim.lift_out_of_floor(env)
    runner.a_prev.zero_()
    runner.history.zero_()
    runner.fresh.fill_(True)
    logs = run_trials(runner, torch.zeros(n, dtype=torch.long, device=device), False, steps(args.horizon_s), None)
    trials = []
    hold = steps(UPRIGHT_HOLD_S)
    for frame, log in zip(picks.tolist(), logs):
        upright = (log["height"] >= FALL_HEIGHT) & (log["tilt"] <= FALL_TILT_DEG)
        got_up = next((t for t in range(len(upright) - hold + 1) if upright[t : t + hold].all()), None)
        trials.append(
            {
                "source_clip": getup.names[int(getup.clip_id[frame])],
                "library_frame": frame,
                "start_height_m": float(log["height"][0]),
                "got_up": got_up is not None,
                "get_up_time_s": None if got_up is None else got_up * CONTROL_DT,
                "final_height_m": float(log["height"][-1]),
            }
        )
    ok = [t for t in trials if t["got_up"]]
    return {
        "stand_reference": stand_info,
        "summary": {
            "trials": n,
            "get_up_rate": len(ok) / max(n, 1),
            "get_up_time_s_mean": float(np.mean([t["get_up_time_s"] for t in ok])) if ok else None,
        },
        "trials": trials,
    }


def run_getup(args, device: torch.device) -> dict:
    kin = G1Kinematics(str(ROBOT_XML), device)
    lafan = lafan_files(args.motion_dir)
    library = MotionLib(lafan, kin, device)
    stand_info = write_stand_clip(library, args.out / "harness_assets" / "stand.csv", seconds=60.0)
    motion = MotionLib([str(args.out / "harness_assets" / "stand.csv"), *lafan], kin, device)
    starts, ends = getup_segments(motion)
    rng = np.random.default_rng(args.seed)
    n = args.trials
    horizon = steps(args.horizon_s)
    runner = Runner(args.ckpt, motion, kin, n, device)
    runner.mdp.visible_recovery = args.mode == "visible"
    segment = rng.integers(0, len(starts), size=n)
    stand = torch.maximum(ends[segment] - GETUP_TAIL, starts[segment] + 1)
    getup = starts[segment] + torch.as_tensor(rng.random(n), dtype=torch.float32, device=device).mul(
        (stand - starts[segment]).float()).long()
    walk_clips = [i for i, name in enumerate(motion.names) if name.startswith("walk")]
    if args.command == "held":
        command = torch.full((n,), int(motion.clip_start[0]), dtype=torch.long, device=device)
    else:
        clips = rng.choice(walk_clips, size=n)
        command = torch.as_tensor([int(motion.clip_start[c]) + int(rng.integers(0, max(int(motion.clip_len[c]) - horizon - 2, 1)))
                                   for c in clips], device=device)
    # robot state: the get-up frame plus the training reset noise, lifted so the lowest tracked body stays put
    p, rotation, v, w, q, qd = (x.clone() for x in motion.ref_state(getup))
    gen = torch.Generator(device="cpu").manual_seed(args.seed)

    def uniform(lo, hi, shape):
        lo, hi = torch.as_tensor(lo, dtype=torch.float32), torch.as_tensor(hi, dtype=torch.float32)
        return (lo + (hi - lo) * torch.rand(shape, generator=gen)).to(device)

    if args.reset_noise:
        p = p + uniform([-0.05, -0.05, -0.01], [0.05, 0.05, 0.01], (n, 3))
        from unisupermimic.rl.algos.supermimic.geometry import so3_exp

        rotation = so3_exp(uniform([-0.1, -0.1, -0.2], [0.1, 0.1, 0.2], (n, 3))) @ rotation
        v = v + uniform([-0.5, -0.5, -0.2], [0.5, 0.5, 0.2], (n, 3))
        w = w + uniform([-0.52, -0.52, -0.78], [0.52, 0.52, 0.78], (n, 3))
        q = q + uniform(-0.1, 0.1, (n, 29))
    q = torch.clamp(q, kin.q_lo, kin.q_hi)
    clean_low = motion.reference(getup).body_p[..., 2].min(-1).values
    noisy_low = kin.forward(p, rotation, v, w, q, qd)[0][..., 2].min(-1).values
    p[:, 2] += torch.relu(clean_low - noisy_low)
    p[:, :2] -= motion.root_p[getup][:, :2] - motion.root_p[command][:, :2]  # start next to the command root
    for env in range(n):
        runner.sim.set_state(env, *(x[env].cpu().numpy() for x in (p, rotation, v, w, q, qd)))
    runner.a_prev.zero_()
    runner.history.zero_()
    runner.fresh.fill_(True)
    task = Task(command, torch.full_like(command, REGIME_R), getup, ends[segment], torch.zeros_like(command),
                torch.zeros_like(command), torch.zeros(n, 2, device=device))
    envs = list(range(n))
    up_at = [None] * n
    handback_at = [None] * n
    ended_at = [None] * n
    fell_after = [False] * n
    hi_after: list[list[float]] = [[] for _ in range(n)]
    heights: list[list[float]] = [[] for _ in range(n)]
    for t_step in range(horizon):
        runner.step(envs, runner.mdp.view_frames(task))
        raw = runner.sim.read(envs)
        state = runner.tensor_state(raw)
        result = step_task(runner.mdp, task, state, soft=False)
        _, hi = runner.body_errors(state, result.mid.f)
        tilt = tilt_deg(raw["R"])
        for env in envs:
            if ended_at[env] is not None:
                continue
            heights[env].append(float(raw["p"][env, 2]))
            if up_at[env] is None and int(result.next.regime[env]) != REGIME_R:
                up_at[env] = t_step + 1
            if handback_at[env] is None and int(result.next.regime[env]) == REGIME_T:
                handback_at[env] = t_step + 1
            if handback_at[env] is not None:
                hi_after[env].append(float(hi[env]))
                if t_step + 1 - handback_at[env] <= steps(3.0) and (raw["p"][env, 2] < FALL_HEIGHT or tilt[env] > FALL_TILT_DEG):
                    fell_after[env] = True
            if bool(result.done[env]) and int(task.regime[env]) != REGIME_T:
                ended_at[env] = t_step + 1  # 2 s persistence end
        task = result.next
    trials = []
    for env in range(n):
        trials.append({
            "segment": int(segment[env]),
            "source_clip": motion.names[int(motion.clip_id[getup[env]])],
            "start_height_m": heights[env][0] if heights[env] else None,
            "stood_up": up_at[env] is not None,
            "time_to_stand_s": None if up_at[env] is None else up_at[env] * CONTROL_DT,
            "handback": handback_at[env] is not None,
            "fell_within_3s_after_handback": fell_after[env],
            "persistence_end": ended_at[env] is not None,
            "hi_mpjpe_after_handback_mm": float(np.mean(hi_after[env]) * 1000) if hi_after[env] else None,
        })
    ok = [t for t in trials if t["stood_up"]]
    back = [t for t in trials if t["handback"]]
    return {
        "stand_reference": stand_info,
        "summary": {
            "trials": n,
            "segments": int(len(starts)),
            "stand_up_rate": len(ok) / n,
            "time_to_stand_s_median": float(np.median([t["time_to_stand_s"] for t in ok])) if ok else None,
            "handback_rate": len(back) / n,
            "fall_within_3s_after_handback_rate": (sum(t["fell_within_3s_after_handback"] for t in back) / len(back)) if back else None,
            "persistence_end_rate": sum(t["persistence_end"] for t in trials) / n,
            "hi_mpjpe_after_handback_mm_mean": float(np.mean([t["hi_mpjpe_after_handback_mm"] for t in back])) if back else None,
        },
        "trials": trials,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--protocol", choices=("tracking", "push", "fallen", "getup"), required=True)
    parser.add_argument("--mode", choices=("visible", "hidden"), default="hidden", help="getup: does the actor see the get-up frames")
    parser.add_argument("--reset-noise", type=int, default=1, help="getup: add the training reset noise (1) or not (0)")
    parser.add_argument("--out", type=Path, required=True, help="output folder (created; JSON per protocol)")
    parser.add_argument("--tag", default=None, help="name of the JSON file (default: the protocol and settings)")
    parser.add_argument("--motion-dir", type=Path, default=MOTION_DIR)
    parser.add_argument("--command", choices=("held", "advancing"), default="held")
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--force-lo", type=float, default=525.0)
    parser.add_argument("--force-hi", type=float, default=575.0)
    parser.add_argument("--horizon-s", type=float, default=20.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--perturb", default=None,
                        help="fixed sim2real context for every environment: 'hard', 'mid' or latency=..,kp=..,kd=..,effort=..,knee=..,mass=..")
    args = parser.parse_args()
    Runner.perturb = parse_perturb(args.perturb)
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    args.out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    if args.protocol == "tracking":
        result = run_tracking(args, device)
        tag = args.tag or "tracking"
    elif args.protocol == "push":
        result = run_push(args, device)
        tag = args.tag or f"push_{args.command}_{args.force_lo:g}-{args.force_hi:g}N_seed{args.seed}"
    elif args.protocol == "getup":
        result = run_getup(args, device)
        tag = args.tag or f"getup_{args.mode}_{args.command}_seed{args.seed}"
    else:
        result = run_fallen(args, device)
        tag = args.tag or f"fallen_seed{args.seed}"
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    result = {"config": config, "wall_s": round(time.time() - started, 1), **result}
    path = args.out / f"{tag}.json"
    path.write_text(json.dumps(result, indent=1))
    summary = {k: v for k, v in result.items() if k not in ("per_clip", "trials", "by_direction")}
    print(json.dumps(summary, indent=1))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
