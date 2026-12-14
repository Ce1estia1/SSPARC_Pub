# Upstream: Uni-SuperMimic

`unisupermimic/` in this folder is the inference part of a whole-body tracking controller built on
**Uni-SuperMimic**, an independent reproduction of [SuperMimic](https://supermimic.github.io) by Motphys:

- Repository: https://github.com/Motphys/Uni-SuperMimic, commit `b052447` ("feat: add MuJoCo and Motrix backends").
- License: Apache-2.0. `LICENSE`, `NOTICE` and `LICENSES/` are kept unchanged (`LICENSES/MIT-supermimic.txt` is the
  license of the SuperMimic reference code that Uni-SuperMimic was written against).

A file changed after the import, or added, says so in its first line, as Apache-2.0 §4(b) asks. What changed, in
short:

- **Recovery task** (`task.py` new, `mdp.py`): the policy also learns to get up after a fall toward a hidden get-up
  reference and hand back to the command, with its own phase machine, rewards and critic features.
- **Power limit** (`mdp.py`): a penalty on mechanical joint power in the get-up regimes.
- **Goal look-ahead spacing** (`motion.py`): the goal frames can be spaced (here 10 frames, 5 control steps apart).
- **No-hand G1** (`assets/robots/g1/supermimic.xml`): the two rubber hands are removed (visual meshes only, 0.17 kg
  each).
- **SONIC-style domain randomization** (training only): mass scales, friction range, angular pushes, freeze frames.
- **On-demand motion library** (`motion.py`) and motion sources (`sources.py` new) for large motion libraries.
- **Evaluation harness** (`harness.py` new): CPU MuJoCo rollouts with the training observation, goal and termination;
  `BatchSim` and `Runner` are what this release uses.
- **Inference subset** (this release): only the modules that the harness imports; the package `__init__.py` files are
  empty (upstream's import the UniLab training stack), so inference needs only PyTorch, MuJoCo and NumPy. Training code,
  configs and tests are not included.

The G1 meshes in `unisupermimic/assets/robots/g1/assets/` are the STL meshes of Unitree's `g1_29dof_rev_1_0` URDF, as
fetched by Uni-SuperMimic's `tools/prepare_supermimic_assets.py` (from the Hugging Face dataset
`lvhaidong/LAFAN1_Retargeting_Dataset`, `robot_description/g1/`); the two rubber-hand meshes are left out.
They are by Unitree Robotics, under the BSD-3-Clause license in `unisupermimic/assets/robots/g1/LICENSE`.

The files at the top of this folder (`tracker.py`, `tracking_video.py`) are new in this release,
under the repository's `LICENSE`.
