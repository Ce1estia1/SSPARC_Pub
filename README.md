<div align="center">

# SSPARC: Stable Streaming Parallel Text-to-Motion Humanoid Robot Controller

[![arXiv](https://img.shields.io/badge/arXiv-2612.39819-b31b1b.svg)](https://arxiv.org/abs/2612.39819)
[![Project Page](https://img.shields.io/badge/Project-Page-2ea44f.svg)](https://rcl-robotics.github.io/ssparc-project/)
[![YouTube](https://img.shields.io/badge/YouTube-Video-red.svg?logo=youtube)](https://www.youtube.com/watch?v=NiOLzkiQhLA)
[![Bilibili](https://img.shields.io/badge/Bilibili-Video-00A1D6.svg?logo=bilibili&logoColor=white)](https://www.bilibili.com/video/BV1mDSgzQErv/)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)

</div>

SSPARC drives a Unitree G1 humanoid from **text timelines**: several instructions, each with its own time interval,
which may overlap and may target different body parts. Two models do the work: a streaming multi-track motion
generator that turns the timeline into G1 reference motion, and a **whole-body controller** that tracks the reference
in physics and gets up by itself after a fall (a [SuperMimic](https://supermimic.github.io)-style policy trained
through a differentiable world model, built on [Uni-SuperMimic](https://github.com/Motphys/Uni-SuperMimic)).

This repository releases the **controller**: its checkpoint and the code to run it in simulation (MuJoCo, CPU). It
tracks any G1 motion in the format below. **The generator is coming soon.** Real-robot deployment and training code
are not part of this release.

## Contents

```
scripts/
  run_controller.py         G1 motion files -> robot motion in MuJoCo (+ video)
  download_checkpoints.sh   downloads checkpoints/controller/policy.pt from the GitHub release
  checkpoints.sha256        checksum of the checkpoint
src/controller/
  tracker.py                Python API (Tracker, load_motion)
  tracking_video.py         side-by-side video (reference | robot)
  unisupermimic/            Uni-SuperMimic subset (inference only) and the G1 MuJoCo model; see UPSTREAM.md
examples/motions/         four 20 s G1 reference motions (*.npy), made with the SSPARC generator
checkpoints/              downloaded weights (not in git)
```

## Installation

Linux, Python 3.10; no GPU needed:

```bash
python3.10 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt                 # a CPU-only torch is enough (--index-url https://download.pytorch.org/whl/cpu)
bash scripts/download_checkpoints.sh            # checkpoints/controller/policy.pt (71 MB)
```

The checkpoint (`checkpoints/controller/policy.pt`, actor only, 17.8 M parameters) is an asset of the release
[v1.0](https://github.com/Ce1estia1/SSPARC_Pub/releases/tag/v1.0) (the same file is in
[RCL-Robotics/SSPARC_Pub](https://github.com/RCL-Robotics/SSPARC_Pub/releases/tag/v1.0)): `ssparc-controller-v1.0.tar`.
`scripts/download_checkpoints.sh` downloads and unpacks it and checks it against `scripts/checkpoints.sha256`; to do it
by hand, unpack the tar file into `checkpoints/`.

Videos are rendered offscreen with EGL (`MUJOCO_GL=egl` is set on Linux unless you set it yourself; `osmesa` also
works).

## Motion format

Every motion file in this repository (controller input and output) is MuJoCo qpos `[T, 36]` at 30 fps: root position
(m), root quaternion wxyz, then the 29 joint angles (rad) in Unitree order (left leg, right leg, waist yaw/roll/pitch,
left arm, right arm); z up, feet on the ground at z = 0.

## Running the controller: `scripts/run_controller.py`

```bash
python scripts/run_controller.py --motion examples/motions/*.npy --out outputs/controller
```

- `--motion` takes one or more files, simulated as one batch: `.npy` `[T, 36]`, `.npz` with key `qpos` (and
  optionally `fps`), or `.csv` with 36 numbers per row (root quaternion xyzw, as in Unitree's LAFAN1 retargeting
  dataset). Your own G1 motions work if they follow the motion format above.
- `--fps` gives the frame rate of the files (default 30) and `--quat` overrides the quaternion order; `--threads`
  (CPU threads, default 8), `--controller-ckpt`, `--no-video`.

Per motion, `--out/<name>/` (the file stem, or the folder name when stems repeat) gets:

| File | What |
|---|---|
| `reference.npy` | the reference, qpos `[T, 36]` at 30 fps |
| `robot.npy`, `robot_50hz.npy` | the simulated robot at 30 fps (same length), and per 50 Hz control step |
| `video.mp4` | reference (left) and robot (right) |
| `summary.json` | fall time and tracking errors |

`fell_at_s` is the first time the pelvis is below 0.35 m (or null), `hi_mpjpe_mm` the mean heading-invariant
body-position error and `mpjpe_mm` the world-frame error, which also counts drift of the root. The rollout starts on
the reference's first frame and is never reset; after a fall the policy gets up by itself.

With 8 CPU threads, the four 20 s examples take about 30 s to simulate.

## Python API

```python
import sys
sys.path.insert(0, "src/controller")   # path from the repository root
from tracker import Tracker, load_motion

reference = load_motion("examples/motions/dance.npy")   # qpos [T, 36], 30 fps; also .npz / .csv (fps=..., quat=...)
result = Tracker().track([reference])[0]                # robot qpos (qpos30, qpos50), fell_at_s, hi_mpjpe_mm, mpjpe_mm
```

## Citation

```bibtex
@misc{sun2026ssparc,
  title={SSPARC: Stable Streaming Parallel Text-to-Motion Humanoid Robot Controller},
  author={Jinyi Sun and Zuxing Lu and Yangsong Zhang and Han Zhou and Kangjie Ye and Ivan Laptev and Xingxing Zuo},
  year={2026},
  eprint={2612.39819},
  archivePrefix={arXiv},
  primaryClass={cs.RO},
  url={https://arxiv.org/abs/2612.39819}
}
```

## Acknowledgements and licenses

- `src/controller/unisupermimic/` is derived from Uni-SuperMimic (Apache-2.0, see `src/controller/LICENSE`,
  `src/controller/NOTICE`, `src/controller/UPSTREAM.md`), which follows the SuperMimic reference code (MIT).
- The G1 robot meshes are by Unitree Robotics (BSD-3-Clause, see
  `src/controller/unisupermimic/assets/robots/g1/LICENSE`).
- The rest of this repository is released under the Apache License 2.0 (`LICENSE`, `NOTICE`): `scripts/`,
  `examples/` and the files we added next to the upstream code (`src/controller/*.py`).
- The checkpoint was trained on motion data derived from AMASS (through HumanML3D) and on other motion-capture
  datasets; its use is also subject to those datasets' licenses.
