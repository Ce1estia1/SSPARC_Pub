# Changed after the import from Uni-SuperMimic b052447; see src/controller/UPSTREAM.md.
"""Reference G1 motions resampled to 50 Hz with tracked-body forward kinematics.

Only the source frames (root position, root quaternion, 29 joint angles at ``src_fps``) are kept on the device.
Everything at the 50 Hz control rate is computed when a frame is queried, with exactly the arithmetic of the
upstream precomputed library: linear interpolation of positions and joints, slerp of the root quaternion,
central differences of the resampled sequence (one-sided at clip ends) for velocities, and torch forward
kinematics for the tracked bodies. The per-frame fields keep the upstream indexing form,
``motion.<field>[frames]``, for any integer frame tensor shape; ``reference(frames)`` returns all fields of a
batch of frames in one pass.
"""

from __future__ import annotations

import csv
import math
import os
from collections.abc import Sequence
from typing import NamedTuple

import torch

from unisupermimic.rl.algos.supermimic.geometry import (
    mat_to_6d,
    quat_slerp,
    quat_to_mat,
    so3_log,
    yaw_mat,
)
from unisupermimic.rl.contracts.supermimic import State

from .kinematics import G1Kinematics

CONTROL_DT = 0.02
BIN_FRAMES = 50


class Reference(NamedTuple):
    """Reference quantities of a batch of 50 Hz frames (leading dims = the frame tensor's shape)."""

    root_p: torch.Tensor
    root_R: torch.Tensor
    root_v: torch.Tensor
    root_w: torch.Tensor
    q: torch.Tensor
    qd: torch.Tensor
    body_p: torch.Tensor | None = None
    body_R: torch.Tensor | None = None
    body_v: torch.Tensor | None = None
    body_w: torch.Tensor | None = None


class _Field:
    """One per-frame quantity of a MotionLib, computed on indexing: ``motion.<name>[frames]``."""

    __slots__ = ("_motion", "_name")

    def __init__(self, motion: MotionLib, name: str):
        self._motion = motion
        self._name = name

    @property
    def device(self) -> torch.device:
        return self._motion.device

    def __len__(self) -> int:
        return self._motion.num_frames

    @property
    def shape(self) -> torch.Size:
        return torch.Size((self._motion.num_frames, *self[0].shape))

    def __getitem__(self, frames) -> torch.Tensor:
        motion = self._motion
        if isinstance(frames, tuple):  # (frames, *trailing): index the field's own dims after selecting frames
            selected = self[frames[0]]
            frame_dims = 0 if isinstance(frames[0], int) else selected.ndim - self[0].ndim
            return selected[(slice(None),) * frame_dims + frames[1:]]
        if isinstance(frames, slice):
            frames = torch.arange(motion.num_frames, device=motion.device)[frames]
        elif not isinstance(frames, torch.Tensor):
            frames = torch.as_tensor(frames, dtype=torch.long, device=motion.device)
        if frames.ndim == 0:
            return motion._field(self._name, frames.reshape(1))[0]
        return motion._field(self._name, frames)


class MotionLib:
    # Spacing of the goal frames in control steps; 1 is upstream's consecutive frames.
    goal_stride: int = 1

    def __init__(
        self,
        files: Sequence[str],
        kin: G1Kinematics,
        device: str | torch.device,
        src_fps: float = 30.0,
    ):
        if not files:
            raise ValueError("MotionLib requires at least one CSV file")
        self.device = torch.device(device)
        self.kin = kin
        self.src_fps = float(src_fps)
        self.names = [os.path.splitext(os.path.basename(file))[0] for file in files]
        positions, quaternions, joint_positions = [], [], []
        lengths, source_lengths = [], []
        for file in files:
            raw = _load_csv(file)
            if raw.shape[0] < 2 or raw.shape[1] != 36:
                raise ValueError(f"{file} must have at least two rows and 36 columns")
            positions.append(raw[:, :3])
            quaternions.append(torch.cat((raw[:, 6:7], raw[:, 3:6]), -1))  # xyzw -> wxyz
            joint_positions.append(raw[:, 7:36])
            lengths.append(_num_frames(raw.shape[0], src_fps))
            source_lengths.append(raw.shape[0])
        self.add_source(positions, quaternions, joint_positions, lengths, source_lengths)

    @classmethod
    def from_clips(cls, clips, kin: G1Kinematics, device: str | torch.device, src_fps: float = 30.0) -> MotionLib:
        """Build from ``sources.Clips`` (names, positions, wxyz quaternions, joints at ``src_fps``)."""
        motion = cls.__new__(cls)
        motion.device = torch.device(device)
        motion.kin = kin
        motion.src_fps = float(src_fps)
        motion.names = list(clips.names)
        source_lengths = [len(p) for p in clips.positions]
        lengths = [_num_frames(n, src_fps) for n in source_lengths]
        motion.add_source(clips.positions, clips.quaternions, clips.joints, lengths, source_lengths)
        return motion

    def add_source(
        self,
        positions: list[torch.Tensor],
        quaternions: list[torch.Tensor],
        joint_positions: list[torch.Tensor],
        lengths: list[int],
        source_lengths: list[int],
    ) -> None:
        """Store the source frames and the clip and bin bookkeeping (quaternions in wxyz)."""
        device = self.device
        self.src_p = torch.cat(positions).to(device=device, dtype=torch.float32)
        self.src_quat = torch.cat(quaternions).to(device=device, dtype=torch.float32)
        self.src_q = torch.cat(joint_positions).to(device=device, dtype=torch.float32)
        self.src_len = torch.tensor(source_lengths, dtype=torch.long, device=device)
        self.src_start = torch.cumsum(
            torch.tensor([0, *source_lengths[:-1]], dtype=torch.long, device=device), 0
        )
        self.clip_len = torch.tensor(lengths, dtype=torch.long, device=device)
        self.clip_start = torch.cumsum(
            torch.tensor([0, *lengths[:-1]], dtype=torch.long, device=device), 0
        )
        self.clip_end = self.clip_start + self.clip_len - 1
        self.num_frames = sum(lengths)

        bins_per_clip = [math.ceil(length / BIN_FRAMES) for length in lengths]
        bin_clip, bin_start = [], []
        for clip, count in enumerate(bins_per_clip):
            for bin_index in range(count):
                bin_clip.append(clip)
                bin_start.append(int(self.clip_start[clip]) + bin_index * BIN_FRAMES)
        self.bin_clip = torch.tensor(bin_clip, dtype=torch.long, device=device)
        self.bin_start = torch.tensor(bin_start, dtype=torch.long, device=device)
        self.num_bins = len(bin_start)
        self.bin_offset = torch.cumsum(
            torch.tensor([0, *bins_per_clip[:-1]], dtype=torch.long, device=device), 0
        )

        for name in (
            "clip_id", "frame_bin", "root_p", "root_R", "root_v", "root_w", "q", "qd",
            "body_p", "body_R", "body_v", "body_w", "root_v_local", "root_w_local", "root_gz",
        ):  # fmt: skip
            setattr(self, name, _Field(self, name))

    def source_bytes(self) -> int:
        """Device memory held by the source frames."""
        return sum(t.numel() * t.element_size() for t in (self.src_p, self.src_quat, self.src_q))

    def _clip_of(self, frames: torch.Tensor) -> torch.Tensor:
        return torch.searchsorted(self.clip_start, frames, right=True) - 1

    def _sample(self, frames: torch.Tensor, clip: torch.Tensor):
        """Interpolated root position, rotation and joints at 50 Hz frames (upstream resampling)."""
        local = frames - self.clip_start[clip]
        sample = local.to(torch.float32) * CONTROL_DT * self.src_fps
        lower = torch.minimum(sample.floor().long(), self.src_len[clip] - 2)
        alpha = (sample - lower.to(torch.float32)).clamp(0, 1)
        index = self.src_start[clip] + lower
        weight = alpha.unsqueeze(-1)
        position = self.src_p[index] * (1 - weight) + self.src_p[index + 1] * weight
        joints = self.src_q[index] * (1 - weight) + self.src_q[index + 1] * weight
        quaternion = quat_slerp(self.src_quat[index], self.src_quat[index + 1], alpha)
        return position, quat_to_mat(quaternion), joints

    def reference(self, frames: torch.Tensor, bodies: bool = True) -> Reference:
        """All reference quantities of the given frames; body FK only when ``bodies``."""
        clip = self._clip_of(frames)
        previous = torch.maximum(frames - 1, self.clip_start[clip])
        following = torch.minimum(frames + 1, self.clip_end[clip])
        position, rotation, joints = self._sample(
            torch.stack((previous, frames, following)), clip.unsqueeze(0).expand(3, *clip.shape)
        )
        # Central differences of the resampled sequence, one-sided at the clip ends (upstream _gradient).
        central = (following - previous) == 2
        divisor = torch.where(central, 2 * CONTROL_DT, CONTROL_DT).to(torch.float32).unsqueeze(-1)
        linear_velocity = (position[2] - position[0]) / divisor
        joint_velocity = (joints[2] - joints[0]) / divisor
        angular_velocity = so3_log(rotation[2] @ rotation[0].transpose(-1, -2)) / divisor
        root = (position[1], rotation[1], linear_velocity, angular_velocity, joints[1], joint_velocity)
        if not bodies:
            return Reference(*root)
        shape = frames.shape
        flat = tuple(x.reshape(-1, *x.shape[len(shape) :]) for x in root)
        body = self.kin.forward(*flat)
        return Reference(*root, *(b.reshape(*shape, *b.shape[1:]) for b in body))

    def _field(self, name: str, frames: torch.Tensor) -> torch.Tensor:
        if name == "clip_id":
            return self._clip_of(frames)
        if name == "frame_bin":
            clip = self._clip_of(frames)
            return self.bin_offset[clip] + torch.div(
                frames - self.clip_start[clip], BIN_FRAMES, rounding_mode="floor"
            )
        if name in ("root_p", "root_R", "q"):
            clip = self._clip_of(frames)
            position, rotation, joints = self._sample(frames, clip)
            return {"root_p": position, "root_R": rotation, "q": joints}[name]
        if name == "root_gz":
            return self._sample(frames, self._clip_of(frames))[1][..., 2, 2]
        reference = self.reference(frames, bodies=name.startswith("body_"))
        if name == "root_v_local":
            return (reference.root_R.transpose(-1, -2) @ reference.root_v.unsqueeze(-1)).squeeze(-1)
        if name == "root_w_local":
            return (reference.root_R.transpose(-1, -2) @ reference.root_w.unsqueeze(-1)).squeeze(-1)
        return getattr(reference, name)

    def future_frames(self, frames: torch.Tensor, num_frames: int) -> torch.Tensor:
        """Return frames+1, frames+1+s, ..., frames+1+(K-1)s (s = goal_stride), clamped at each clip's last frame."""
        end = self.clip_end[self._clip_of(frames)]
        offsets = 1 + self.goal_stride * torch.arange(num_frames, device=frames.device)
        future = frames.unsqueeze(-1) + offsets
        return torch.minimum(future, end.unsqueeze(-1))

    def goal(self, frames: torch.Tensor, num_frames: int) -> torch.Tensor:
        """Build future reference features in the current reference heading frame."""
        future = self.future_frames(frames, num_frames)
        position, rotation, _ = self._sample(frames, self._clip_of(frames))
        ahead = self.reference(future, bodies=False)
        heading = yaw_mat(rotation)
        heading_t = heading.transpose(-1, -2).unsqueeze(1)
        position_delta = (heading_t @ (ahead.root_p - position.unsqueeze(1)).unsqueeze(-1)).squeeze(-1)
        future_rotation = mat_to_6d(heading_t @ ahead.root_R)
        future_rotation_t = ahead.root_R.transpose(-1, -2)
        features = torch.cat(
            (
                position_delta,
                future_rotation,
                (future_rotation_t @ ahead.root_v.unsqueeze(-1)).squeeze(-1),
                (future_rotation_t @ ahead.root_w.unsqueeze(-1)).squeeze(-1),
                ahead.q,
                ahead.qd * 0.1,
            ),
            -1,
        )
        return features.reshape(frames.shape[0], -1)

    def ref_state(self, frames: torch.Tensor) -> State:
        return tuple(self.reference(frames, bodies=False))[:6]  # pyright: ignore[reportReturnType]


def _num_frames(source_frames: int, src_fps: float) -> int:
    """Number of 50 Hz frames of a clip with ``source_frames`` rows (upstream's resampling length)."""
    duration = (source_frames - 1) / src_fps
    return math.floor(duration / CONTROL_DT) + 1


def _load_csv(path: str) -> torch.Tensor:
    with open(path, encoding="utf-8", newline="") as stream:
        rows = [
            [float(value) for value in row]
            for row in csv.reader(stream)
            if row and not row[0].lstrip().startswith("#")
        ]
    if not rows:
        raise ValueError(f"{path} is empty")
    return torch.tensor(rows, dtype=torch.float32)
