"""Track G1 reference motion with the whole-body controller in MuJoCo (CPU).

The controller is a SuperMimic-style policy trained through a differentiable world model, with SONIC-style domain
randomization, hidden-reference fall recovery and a power limit (checkpoint `checkpoints/controller/policy.pt`). It is
run through the evaluation harness of `src/controller/unisupermimic/.../harness.py`: the training scene without hands,
5 ms physics, 50 Hz control, nominal physics, floor friction 1.0. Each rollout starts on the reference's first frame
with the reference velocities and lasts as long as the reference; it is not cut at a fall (the policy gets up by
itself).

Reference motion: MuJoCo qpos [T, 36] (root xyz in metres, root quaternion wxyz, 29 joint angles in Unitree order:
left leg, right leg, waist yaw/roll/pitch, left arm, right arm), z up, feet on the ground at z = 0, 30 fps by default.
This module needs only the `src/controller/` folder (it puts that folder on `sys.path`) and `checkpoints/controller/`.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

if sys.platform.startswith("linux"):
    # offscreen rendering on headless servers; MuJoCo reads this when it is first imported
    os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np  # noqa: E402
import torch  # noqa: E402

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from unisupermimic.tasks.motion_tracking.g1.supermimic import harness as H  # noqa: E402
from unisupermimic.tasks.motion_tracking.g1.supermimic.kinematics import G1Kinematics  # noqa: E402
from unisupermimic.tasks.motion_tracking.g1.supermimic.motion import CONTROL_DT, MotionLib  # noqa: E402
from unisupermimic.tasks.motion_tracking.g1.supermimic.sources import Clips  # noqa: E402

DEFAULT_CKPT = HERE.parents[1] / "checkpoints" / "controller" / "policy.pt"  # src/controller -> repository root
FPS = 30.0  # reference and 30 fps output motion
FALL_Z = 0.35  # a rollout has fallen once the pelvis is below 0.35 m


def load_motion(path: Path, fps: float = FPS, quat: str | None = None) -> np.ndarray:
    """Read a G1 motion file and return qpos [T, 36] at 30 fps with a wxyz root quaternion.

    `.npy`: an array [T, 36]; `.npz`: key `qpos` [T, 36] (its `fps` key, if present, overrides `fps`); `.csv`: T rows
    of 36 numbers, no header. `fps` is the frame rate of the file and `quat` the order of its root quaternion; by
    default `xyzw` for `.csv` (the layout of Unitree's LAFAN1 retargeting dataset, as Uni-SuperMimic reads it) and
    `wxyz` (MuJoCo) for `.npy` and `.npz`. A file at 30 fps is returned unchanged apart from the quaternion order."""
    path = Path(path)
    if quat is None:
        quat = "xyzw" if path.suffix == ".csv" else "wxyz"
    if path.suffix == ".npy":
        q = np.load(path)
    elif path.suffix == ".npz":
        with np.load(path) as data:
            q = data["qpos"]
            if "fps" in data:
                fps = float(data["fps"])
    elif path.suffix == ".csv":
        q = np.loadtxt(path, delimiter=",", ndmin=2)
    else:
        raise ValueError(f"{path}: expected .npy, .npz or .csv")
    q = np.asarray(q, dtype=np.float64)
    if q.ndim != 2 or q.shape[1] != 36 or len(q) < 2:
        raise ValueError(f"{path}: expected qpos [T >= 2, 36], got {q.shape}")
    if quat == "xyzw":
        q = np.concatenate([q[:, :3], q[:, [6, 3, 4, 5]], q[:, 7:]], axis=1)
    elif quat != "wxyz":
        raise ValueError(f"quat must be wxyz or xyzw, got {quat!r}")
    return resample_qpos(q, fps, FPS)


def canonical_quat(quat: np.ndarray) -> np.ndarray:
    """Normalise wxyz quaternions and make consecutive ones lie in the same hemisphere."""
    q = np.asarray(quat, dtype=np.float64)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    q = q.copy()
    for t in range(1, len(q)):
        if np.dot(q[t], q[t - 1]) < 0.0:
            q[t] = -q[t]
    return q


def _slerp(q0: np.ndarray, q1: np.ndarray, w: np.ndarray) -> np.ndarray:
    dot = np.sum(q0 * q1, axis=-1, keepdims=True)
    q1 = np.where(dot < 0.0, -q1, q1)
    dot = np.abs(dot).clip(max=1.0)
    theta = np.arccos(dot)
    sin = np.sin(theta)
    small = sin < 1e-6
    a = np.where(small, 1.0 - w, np.sin((1.0 - w) * theta) / np.where(small, 1.0, sin))
    b = np.where(small, w, np.sin(w * theta) / np.where(small, 1.0, sin))
    out = a * q0 + b * q1
    return out / np.linalg.norm(out, axis=-1, keepdims=True)


def resample_qpos(qpos: np.ndarray, fps_in: float, fps_out: float) -> np.ndarray:
    """Resample [T, 7 + n] qpos at t = k / fps_out: positions and joints linearly, the root quaternion by slerp."""
    qpos = np.asarray(qpos, dtype=np.float64)
    if abs(fps_in - fps_out) < 1e-9:
        return qpos.copy()
    duration = (len(qpos) - 1) / fps_in
    times = np.arange(int(np.floor(duration * fps_out + 1e-9)) + 1) / fps_out
    pos = times * fps_in
    i0 = np.clip(np.floor(pos).astype(int), 0, len(qpos) - 1)
    i1 = np.clip(i0 + 1, 0, len(qpos) - 1)
    w = (pos - i0)[:, None]
    out = (1.0 - w) * qpos[i0] + w * qpos[i1]
    quat = canonical_quat(qpos[:, 3:7])
    out[:, 3:7] = _slerp(quat[i0], quat[i1], w)
    return out


class Tracker:
    """Batched CPU MuJoCo rollouts of the controller on reference motions."""

    def __init__(self, ckpt: Path = DEFAULT_CKPT, threads: int = 8):
        self.ckpt = Path(ckpt)
        torch.set_num_threads(threads)
        self.kin = G1Kinematics(str(H.ROBOT_XML), "cpu")

    def track(self, refs: list[np.ndarray]) -> list[dict]:
        """refs: qpos [T, 36] at 30 fps. Per reference: `qpos50` (robot qpos per 50 Hz control step, frame 0 = start),
        `qpos30` (the same at 30 fps, as long as the reference), `fell_at_s` (first time the pelvis is below 0.35 m, or
        None), `hi_mpjpe_mm` (mean heading-invariant body-position error to the reference: the pose error, each side
        expressed in its own heading frame) and `mpjpe_mm` (mean world-frame body-position error, which also counts
        drift of the root)."""
        clips = Clips()
        for i, q in enumerate(refs):
            clips.add_qpos(f"{i:05d}", np.asarray(q, dtype=np.float64))
        motion = MotionLib.from_clips(clips, self.kin, "cpu", src_fps=FPS)
        runner = H.Runner(self.ckpt, motion, self.kin, len(refs), torch.device("cpu"))
        with torch.inference_mode():
            traj, mpjpe, hi = self._rollout(runner, motion)
        out = []
        for i, t in enumerate(traj):
            low = np.nonzero(t[:, 2] < FALL_Z)[0]
            q30 = resample_qpos(t, 1.0 / CONTROL_DT, FPS)
            n30 = len(refs[i])
            q30 = np.concatenate([q30, np.repeat(q30[-1:], max(0, n30 - len(q30)), 0)])[:n30]
            out.append({"qpos50": t.astype(np.float32), "qpos30": q30.astype(np.float32),
                        "fell_at_s": None if len(low) == 0 else round(float(low[0]) * CONTROL_DT, 2),
                        "hi_mpjpe_mm": round(float(hi[i]), 1), "mpjpe_mm": round(float(mpjpe[i]), 1)})
        return out

    @staticmethod
    def _rollout(runner: H.Runner, motion: MotionLib) -> tuple[list[np.ndarray], np.ndarray, np.ndarray]:
        n = len(motion.names)
        sim = runner.sim
        runner.reset(motion.clip_start.clone())
        frames = motion.clip_start.clone()
        done = torch.zeros(n, dtype=torch.bool)
        err, err_hi, count = torch.zeros(n), torch.zeros(n), torch.zeros(n)
        traj = [[sim.data[e].qpos.copy()] for e in range(n)]
        while not bool(done.all()):
            envs = (~done).nonzero().flatten().tolist()
            index = torch.as_tensor(envs)
            f = frames[index]
            runner.step(envs, f)
            for e in envs:
                traj[e].append(sim.data[e].qpos.copy())
            state = runner.tensor_state(sim.read(envs))
            nxt = f + 1
            world, hi = runner.body_errors(state, nxt)
            err[index] += world
            err_hi[index] += hi
            count[index] += 1
            frames[index] = nxt
            done[index] = nxt >= motion.clip_end[motion.clip_id[nxt]]
        steps = count.clamp(min=1)
        return [np.asarray(t) for t in traj], (err / steps * 1000).numpy(), (err_hi / steps * 1000).numpy()
