# New file, not part of Uni-SuperMimic b052447; see src/controller/UPSTREAM.md.
"""Motion sources for the stable-SuperMimic library, read in place without converting any data.

A source spec is a string:

- ``csv:<file, folder or glob>``: Uni-SuperMimic CSVs (root xyz, quaternion xyzw, 29 joints), e.g. the LAFAN1 clips;
  a glob such as ``<folder>/fallAndGetUp*.csv`` takes only the matching files.
- ``g1:<filtered_motions folder>:<lists folder>:<split>[:<dataset>]``: our G1 ground truth,
  ``<ds>/unitree_g1/<id>_unitree_g1.npz`` with ``qpos`` [T, 36] (wxyz) for the ids of ``<lists>/<ds>_<split>_keep.txt``
  and both datasets (humanml3d, timeline_v4_rotfix), or only ``<dataset>``. ``<split>`` and ``<dataset>`` may join
  several with ``+`` (``train+val+test``). The evaluation sets draw only on the val/test splits, so ``train`` holds
  them out.
- ``bones:<folder>``: BONES-SEED retargeted to the G1 with EMR (``G1MultiTimeline/BONES-SEED-EMR``, flat-floor set),
  every move of ``<folder>/unitree_g1/part_*.npz`` (``names``, ``start``, ``length`` and ``q`` [sum(length), 36]
  float32: base xyz, quaternion wxyz, 29 joints in the G1 natural order, 30 fps), with the generator's step filters.
- ``gen:<runs folder>``: generator outputs, every ``*/*/train-refs/qpos/*.npy`` ([T, 36] float32, wxyz) under the
  folder, de-duplicated by content (runs that share a seed repeat the same streams). Clips with a joint step above
  ``MAX_JOINT_STEP`` rad or a root step above ``MAX_ROOT_STEP`` m between two source frames are left out: about 2 %
  of the generator streams flip joints between their limits (e.g. shoulder yaw +2.618 -> -2.618 in one frame) and
  one jumps its root, which no robot can track.

All sources are 30 fps. ``load_sources`` returns per-clip names, root positions, wxyz quaternions and joints, ready
for ``MotionLib.from_arrays``.
"""

from __future__ import annotations

import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

G1_DATASETS = ("humanml3d", "timeline_v4_rotfix")
SOURCE_FPS = 30.0
MAX_JOINT_STEP = 1.5  # rad per source frame (45 rad/s); the G1 ground truth and LAFAN1 stay below it
MAX_ROOT_STEP = 0.5  # m per source frame (15 m/s); likewise


class Clips:
    """Source clips as host tensors: names, positions [T,3], quaternions wxyz [T,4], joints [T,29]."""

    def __init__(self):
        self.names: list[str] = []
        self.positions: list[torch.Tensor] = []
        self.quaternions: list[torch.Tensor] = []
        self.joints: list[torch.Tensor] = []
        self.report: dict[str, dict] = {}

    def add_qpos(self, name: str, qpos: np.ndarray) -> None:
        qpos = torch.as_tensor(np.ascontiguousarray(qpos, dtype=np.float32))
        if qpos.ndim != 2 or qpos.shape[1] != 36 or qpos.shape[0] < 2:
            raise ValueError(f"{name}: qpos must be [T>=2, 36], got {tuple(qpos.shape)}")
        self.names.append(name)
        self.positions.append(qpos[:, :3])
        self.quaternions.append(qpos[:, 3:7])
        self.joints.append(qpos[:, 7:])

    def hours(self) -> float:
        return sum(len(p) - 1 for p in self.positions) / SOURCE_FPS / 3600


def _read_csv(path: Path) -> np.ndarray:
    rows = np.loadtxt(path, delimiter=",", comments="#", dtype=np.float32, ndmin=2)
    if rows.shape[1] != 36:
        raise ValueError(f"{path} must have 36 columns")
    qpos = rows.copy()
    qpos[:, 3:7] = rows[:, [6, 3, 4, 5]]  # xyzw -> wxyz
    return qpos


def add_csv(clips: Clips, target: str) -> None:
    path = Path(target)
    if any(char in path.name for char in "*?["):
        files = sorted(path.parent.glob(path.name))
        if not files:
            raise FileNotFoundError(f"no CSV matches {target}")
    else:
        files = sorted(path.glob("*.csv")) if path.is_dir() else [path]
    for file in files:
        clips.add_qpos(file.stem, _read_csv(file))
    clips.report[f"csv:{target}"] = {"clips": len(files)}


def add_g1(clips: Clips, motions: str, lists: str, split: str, workers: int = 16,
           datasets: tuple[str, ...] = G1_DATASETS) -> None:
    unknown = sorted(set(datasets) - set(G1_DATASETS))
    if unknown:
        raise ValueError(f"unknown G1 datasets {unknown} (expected {G1_DATASETS})")
    jobs = []
    for dataset in datasets:
        for part in split.split("+"):
            ids = [line.strip() for line in open(Path(lists) / f"{dataset}_{part}_keep.txt") if line.strip()]
            jobs += [(f"{dataset}/{clip_id}", Path(motions) / dataset / "unitree_g1" / f"{clip_id}_unitree_g1.npz")
                     for clip_id in ids]

    def read(job):
        with np.load(job[1], allow_pickle=False) as data:
            fps = float(data["fps"][0]) if "fps" in data.files else SOURCE_FPS
            if abs(fps - SOURCE_FPS) > 1e-6:
                raise ValueError(f"{job[1]}: fps {fps}, expected {SOURCE_FPS}")
            return job[0], data["qpos"]

    with ThreadPoolExecutor(workers) as pool:
        for name, qpos in pool.map(read, jobs):
            clips.add_qpos(name, qpos)
    key = f"g1:{split}" if tuple(datasets) == G1_DATASETS else f"g1:{split}:{'+'.join(datasets)}"
    clips.report[key] = {"clips": len(jobs)}


def add_generator(clips: Clips, runs: str) -> None:
    files = sorted(Path(runs).glob("*/*/train-refs/qpos/*.npy"))
    seen: dict[str, str] = {}
    duplicates = 0
    flips: list[str] = []
    jumps: list[str] = []
    for file in files:
        qpos = np.load(file)
        digest = hashlib.sha256(np.ascontiguousarray(qpos, dtype=np.float32).tobytes()).hexdigest()
        if digest in seen:
            duplicates += 1
            continue
        name = f"gen/{file.parents[2].parent.name}/{file.parents[2].name}/{file.stem}"
        seen[digest] = name
        if len(qpos) > 1 and float(np.abs(np.diff(qpos[:, 7:], axis=0)).max()) > MAX_JOINT_STEP:
            flips.append(name)
            continue
        if len(qpos) > 1 and float(np.linalg.norm(np.diff(qpos[:, :3], axis=0), axis=-1).max()) > MAX_ROOT_STEP:
            jumps.append(name)
            continue
        clips.add_qpos(name, qpos)
    clips.report[f"gen:{runs}"] = {"files": len(files), "unique": len(seen), "duplicates": duplicates,
                                   "left_out_joint_flips": len(flips), "left_out_root_jumps": len(jumps)}


def add_bones(clips: Clips, folder: str) -> None:
    from .robot import G1_JOINT_NAMES

    files = sorted(Path(folder).glob("unitree_g1/part_*.npz"))
    if not files:
        raise FileNotFoundError(f"no unitree_g1/part_*.npz under {folder}")
    moves, flips, jumps = 0, 0, 0
    for file in files:
        with np.load(file, allow_pickle=False) as data:
            if [str(name) for name in data["joint_names"]] != list(G1_JOINT_NAMES):
                raise ValueError(f"{file}: joint order differs from the G1 natural order")
            fps = float(np.asarray(data["fps"]).reshape(-1)[0])
            if abs(fps - SOURCE_FPS) > 1e-6:
                raise ValueError(f"{file}: fps {fps}, expected {SOURCE_FPS}")
            q = data["q"]
            for name, start, length in zip(data["names"], data["start"].tolist(), data["length"].tolist()):
                qpos = q[start : start + length]
                moves += 1
                if len(qpos) > 1 and float(np.abs(np.diff(qpos[:, 7:], axis=0)).max()) > MAX_JOINT_STEP:
                    flips += 1
                    continue
                if len(qpos) > 1 and float(np.linalg.norm(np.diff(qpos[:, :3], axis=0), axis=-1).max()) > MAX_ROOT_STEP:
                    jumps += 1
                    continue
                clips.add_qpos(f"bones/{name}", qpos)
    clips.report[f"bones:{folder}"] = {"moves": moves, "left_out_joint_flips": flips, "left_out_root_jumps": jumps}


def add_freeze_frames(clips: Clips, prob: float, max_hold_s: float, seed: int = 0, exclude: str = "") -> int:
    """SONIC-style freeze-frame augmentation (gear_sonic ``motion_lib_base`` ``freeze_frame_aug``): with probability
    ``prob`` a clip gets a copy that plays up to a random source frame k and then holds frame k (the reference stops:
    zero velocities) for the rest of the clip, at most ``max_hold_s``. The originals stay; clips whose name contains
    ``exclude`` or one of its ``|``-separated parts (the get-up clips, whose segments the recovery task finds by
    name) get no copy. Returns the copies."""
    if not 0.0 <= prob <= 1.0:
        raise ValueError(f"freeze-frame probability must be in [0, 1], got {prob}")
    if max_hold_s <= 0.0:
        raise ValueError(f"freeze-frame max hold must be positive, got {max_hold_s}")
    if prob == 0.0:
        return 0
    rng = np.random.default_rng(seed)
    hold_max = max(1, int(round(max_hold_s * SOURCE_FPS)))
    copies = 0
    excluded = [part for part in exclude.split("|") if part]
    for i in range(len(clips.names)):  # the copies appended below are not revisited
        name = clips.names[i]
        if any(part in name for part in excluded) or rng.random() >= prob:
            continue
        length = len(clips.positions[i])
        if length < 3:
            continue
        k = int(rng.integers(1, length - 1))
        hold = min(length - 1 - k, hold_max)
        index = torch.cat((torch.arange(k + 1), torch.full((hold,), k, dtype=torch.long)))
        clips.names.append(f"{name}~freeze{k}")
        clips.positions.append(clips.positions[i][index])
        clips.quaternions.append(clips.quaternions[i][index])
        clips.joints.append(clips.joints[i][index])
        copies += 1
    clips.report["freeze_frames"] = {"copies": copies, "prob": prob, "max_hold_s": max_hold_s, "seed": seed}
    return copies


def load_sources(specs: list[str]) -> Clips:
    clips = Clips()
    for spec in specs:
        kind, _, rest = spec.partition(":")
        if kind == "csv":
            add_csv(clips, rest)
        elif kind == "g1":
            parts = rest.split(":")
            if len(parts) == 3:
                add_g1(clips, *parts)
            elif len(parts) == 4:
                add_g1(clips, *parts[:3], datasets=tuple(parts[3].split("+")))
            else:
                raise ValueError(f"g1 source {spec!r}: expected g1:<motions>:<lists>:<split>[:<dataset>]")
        elif kind == "gen":
            add_generator(clips, rest)
        elif kind == "bones":
            add_bones(clips, rest)
        else:
            raise ValueError(f"unknown motion source {spec!r} (expected csv:, g1:, gen: or bones:)")
    if len(set(clips.names)) != len(clips.names):
        raise ValueError("motion sources produce duplicate clip names")
    return clips
