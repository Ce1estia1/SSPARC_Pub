# New file, not part of Uni-SuperMimic b052447; see src/controller/UPSTREAM.md.
"""Stable-SuperMimic task state, phase machine and get-up segments.

Regimes: T (tracking the
command), R (recovery toward a hidden get-up reference), X (cross-fade back to the command). The phase machine is the
same function in the simulator and in imagination; its counters and switches are hard (no gradient).
"""

from __future__ import annotations

from typing import NamedTuple

import torch

REGIME_T, REGIME_R, REGIME_X = 0, 1, 2
TRANSITION_STEPS = 75  # 1.5 s cross-fade X -> T
PERSIST_STEPS = 100  # 2 s of a failing target test ends a recovery episode
GETUP_WEIGHT = 2.5
GETUP_DOWN_HEIGHT = 0.35  # reference pelvis height below which a get-up frame counts as "on the floor"
GETUP_UP_HEIGHT = 0.65  # reference pelvis height at which the reference stands again
GETUP_UP_TILT = 0.9  # reference gravity z of the pelvis frame (R[2,2]) at which it stands upright
GETUP_TAIL = 25  # frames after standing up that still belong to the get-up segment (0.5 s)


class Task(NamedTuple):
    """Per-environment task state; every field has the environment batch shape (``dxy``: [..., 2])."""

    f: torch.Tensor  # command frame
    regime: torch.Tensor
    g: torch.Tensor  # get-up frame (equals f in T)
    g_end: torch.Tensor  # last frame of the get-up segment (equals f in T)
    n_err: torch.Tensor
    m: torch.Tensor
    dxy: torch.Tensor


class Step(NamedTuple):
    mid: Task  # frames advanced, regime unchanged: the task the step's reward and tests use
    next: Task  # after the regime switches
    fail: torch.Tensor  # hard target test of the step (bool)
    done: torch.Tensor  # hard episode end: tracking failure (T) or 2 s persistence (R, X)
    soft_done: torch.Tensor  # imagination termination probability (zero on non-final R/X steps)


def tracking_task(frames: torch.Tensor) -> Task:
    zeros = torch.zeros_like(frames)
    return Task(frames, zeros, frames, frames, zeros, zeros, torch.zeros(*frames.shape, 2, device=frames.device))


def step_task(mdp, task: Task, state, soft: bool = True) -> Step:
    """Advance the task state over one control step ending in ``state``."""
    is_t, is_r, is_x = task.regime == REGIME_T, task.regime == REGIME_R, task.regime == REGIME_X
    f = task.f + 1
    g = torch.where(is_r, torch.minimum(task.g + 1, task.g_end), torch.where(is_x, task.g, f))
    g_end = torch.where(is_t, f, task.g_end)
    m = torch.where(is_x, task.m + 1, torch.zeros_like(task.m))
    target = torch.where(is_r, g, f)
    fail = mdp.termination(state, target)
    n_err = torch.where(is_t, torch.zeros_like(task.n_err), (task.n_err + 1) * fail.long())
    persist_end = ~is_t & (n_err >= PERSIST_STEPS)
    done = (is_t & fail) | persist_end
    if soft:
        probability = mdp.soft_termination(state, target)
        soft_done = torch.where(is_t | persist_end, probability, torch.zeros_like(probability))
    else:
        soft_done = done.float()
    mid = Task(f, task.regime, g, g_end, n_err, m, task.dxy)

    to_x = is_r & (g >= task.g_end) & ~fail
    to_t = is_x & (m >= TRANSITION_STEPS)
    robot_xy = state[0][..., :2].detach()
    command_xy = mdp.motion.root_p[f][..., :2]
    dxy = torch.where(to_x.unsqueeze(-1), robot_xy - command_xy, task.dxy)
    regime = torch.where(to_x, torch.full_like(task.regime, REGIME_X), task.regime)
    regime = torch.where(to_t, torch.full_like(task.regime, REGIME_T), regime)
    nxt = Task(
        f,
        regime,
        torch.where(to_t, f, g),
        torch.where(to_t, f, g_end),
        torch.where(to_t, torch.zeros_like(n_err), n_err),
        torch.where(to_x | to_t, torch.zeros_like(m), m),
        dxy,
    )
    return Step(mid, nxt, fail, done, soft_done)


def getup_segments(motion, name_pattern: str = "fallAndGetUp") -> tuple[torch.Tensor, torch.Tensor]:
    """Get-up segments of the clips whose name contains ``name_pattern`` or one of its ``|``-separated parts.

    A segment starts at the first reference frame of a run with pelvis height below ``GETUP_DOWN_HEIGHT`` and ends
    ``GETUP_TAIL`` frames after the reference stands again (height >= ``GETUP_UP_HEIGHT`` and upright); a run that
    never stands up before the clip end is dropped. Returns (start frames, end frames) in library frame indices.
    """
    patterns = [part for part in name_pattern.split("|") if part]
    starts, ends = [], []
    for clip, name in enumerate(motion.names):
        if not any(part in name for part in patterns):
            continue
        first, last = int(motion.clip_start[clip]), int(motion.clip_end[clip])
        frames = torch.arange(first, last + 1, device=motion.device)
        rotation = motion.root_R[frames]
        height = motion.root_p[frames][:, 2]
        down = (height < GETUP_DOWN_HEIGHT).tolist()
        up = ((height >= GETUP_UP_HEIGHT) & (rotation[:, 2, 2] >= GETUP_UP_TILT)).tolist()
        index = 0
        while index < len(down):
            if not down[index]:
                index += 1
                continue
            stand = next((k for k in range(index, len(up)) if up[k]), None)
            if stand is None:
                break
            starts.append(first + index)
            ends.append(min(first + stand + GETUP_TAIL, last))
            index = stand + 1
    device = motion.device
    return torch.tensor(starts, dtype=torch.long, device=device), torch.tensor(ends, dtype=torch.long, device=device)
