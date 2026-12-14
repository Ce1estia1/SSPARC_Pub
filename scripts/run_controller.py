"""Track G1 motion files with the whole-body controller in MuJoCo (CPU, checkpoints/controller/).

Motion files (`--motion`): MuJoCo qpos [T, 36] = root xyz in metres, root quaternion, 29 joint angles in Unitree order
(left leg, right leg, waist yaw/roll/pitch, left arm, right arm); z up, feet on the ground at z = 0.
- `.npy` [T, 36] or `.npz` with key `qpos` (and optionally `fps`): quaternion wxyz (MuJoCo order);
- `.csv` with 36 numbers per row, no header: quaternion xyzw, the layout of Unitree's LAFAN1 retargeting dataset;
- `--fps` (default 30) is the frame rate of the files; `--quat` overrides the quaternion order.
All files are simulated as one batch.

Output, per motion, in `--out/<name>/` (the file stem, or the folder name when stems repeat):
- `reference.npy`  the reference, MuJoCo qpos [T, 36] at 30 fps, quaternion wxyz
- `robot.npy`      the simulated robot at 30 fps, same layout and length
- `robot_50hz.npy` the simulated robot per 50 Hz control step
- `video.mp4`      reference (left) and robot (right); skipped with --no-video
- `summary.json`   fall time and mean body-position errors

The rollout starts on the reference's first frame with its velocities and is never reset: the policy gets up by itself
after a fall, which shows in `fell_at_s`.

Example:
    python scripts/run_controller.py --motion examples/motions/*.npy --out outputs/controller
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src" / "controller"))

import numpy as np  # noqa: E402

from tracker import DEFAULT_CKPT, FPS, Tracker, load_motion  # noqa: E402  (tracker sets MUJOCO_GL=egl on Linux)


def output_names(paths: list[Path]) -> list[str]:
    """The file stems; the parent folders' names if stems repeat (e.g. <name>/reference.npy)."""
    for names in ([p.stem for p in paths], [p.resolve().parent.name for p in paths]):
        if len(set(names)) == len(names):
            return names
    raise SystemExit("give motion files with distinct names, or distinct folder names")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--motion", type=Path, nargs="+", required=True, help=".npy / .npz / .csv qpos files")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--fps", type=float, default=30.0, help="frame rate of the motion files")
    ap.add_argument("--quat", choices=["wxyz", "xyzw"], default=None,
                    help="root quaternion order of the motion files (default: xyzw for .csv, wxyz otherwise)")
    ap.add_argument("--controller-ckpt", type=Path, default=None,
                    help="policy file (default: checkpoints/controller/policy.pt)")
    ap.add_argument("--threads", type=int, default=8, help="CPU threads")
    ap.add_argument("--no-video", action="store_true")
    a = ap.parse_args()

    names = output_names(a.motion)
    refs = [load_motion(p, fps=a.fps, quat=a.quat) for p in a.motion]
    t0 = time.time()
    results = Tracker(a.controller_ckpt or DEFAULT_CKPT, threads=a.threads).track(refs)
    print(f"simulated {len(refs)} motion(s) in {time.time() - t0:.1f} s", flush=True)

    for path, name, ref, res in zip(a.motion, names, refs, results):
        d = a.out / name
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / "reference.npy", np.asarray(ref, dtype=np.float32))
        np.save(d / "robot.npy", res["qpos30"])
        np.save(d / "robot_50hz.npy", res["qpos50"])
        summary = {"name": name, "motion": str(path), "seconds": round(len(ref) / FPS, 2),
                   "fell_at_s": res["fell_at_s"], "hi_mpjpe_mm": res["hi_mpjpe_mm"], "mpjpe_mm": res["mpjpe_mm"]}
        (d / "summary.json").write_text(json.dumps(summary, indent=1))
        if not a.no_video:
            from tracking_video import render_video
            render_video(d / "video.mp4", ref, res["qpos30"], labels=("reference", "controller in MuJoCo"))
        print(json.dumps({k: summary[k] for k in ("name", "seconds", "fell_at_s", "hi_mpjpe_mm")}), flush=True)


if __name__ == "__main__":
    main()
