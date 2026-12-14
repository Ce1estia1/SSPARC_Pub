"""Side-by-side MuJoCo videos: a reference motion (left) and the robot in simulation (right).

Both views use the controller's scene; the camera follows each robot's pelvis. Text overlays name the instructions
active at the current time. Rendering needs an OpenGL backend: on Linux MUJOCO_GL=egl is set unless it is already set
(osmesa also works); on macOS and Windows MuJoCo's default backend is used.
"""
from __future__ import annotations

from pathlib import Path

from tracker import FPS  # noqa: F401  (sets MUJOCO_GL and puts src/controller/ on sys.path before mujoco is imported)

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from unisupermimic.tasks.motion_tracking.g1.supermimic import harness as H  # noqa: E402
from unisupermimic.tasks.motion_tracking.g1.supermimic.robot import G1_JOINT_NAMES  # noqa: E402


def _font(size: int):
    for path in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/Library/Fonts/Arial.ttf",
                 "C:/Windows/Fonts/arial.ttf"):
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


class SideBySide:
    def __init__(self, width: int = 640, height: int = 480):
        self.model = mujoco.MjModel.from_xml_path(str(H.SCENE_XML))
        joints = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in G1_JOINT_NAMES]
        self.qadr = np.array([self.model.jnt_qposadr[j] for j in joints])
        self.data = mujoco.MjData(self.model)
        self.w, self.h = width, height
        self.renderer = mujoco.Renderer(self.model, height, width)
        self.cam = mujoco.MjvCamera()
        self.cam.distance, self.cam.azimuth, self.cam.elevation = 3.2, 135.0, -15.0
        self.font, self.small = _font(18), _font(15)

    def view(self, qpos36: np.ndarray) -> np.ndarray:
        self.data.qpos[:] = 0.0
        self.data.qpos[:7] = qpos36[:7]
        self.data.qpos[self.qadr] = qpos36[7:36]
        mujoco.mj_forward(self.model, self.data)
        self.cam.lookat[:] = [self.data.qpos[0], self.data.qpos[1], 0.75]
        self.renderer.update_scene(self.data, self.cam)
        return self.renderer.render()

    def frame(self, ref36: np.ndarray, robot36: np.ndarray, t: float, active: list[str],
              labels: tuple[str, str] = ("reference", "controller in MuJoCo")) -> np.ndarray:
        img = Image.fromarray(np.concatenate([self.view(ref36), self.view(robot36)], axis=1))
        draw = ImageDraw.Draw(img)
        draw.rectangle([0, 0, 2 * self.w, 28], fill=(12, 12, 14))
        draw.text((10, 4), labels[0], font=self.font, fill=(235, 235, 235))
        draw.text((self.w + 10, 4), labels[1], font=self.font, fill=(235, 235, 235))
        y = self.h - 24 - 20 * len(active)
        draw.rectangle([0, y - 6, 2 * self.w, self.h], fill=(12, 12, 14))
        for i, text in enumerate(active):
            draw.text((10, y + 20 * i - 2), text, font=self.small, fill=(150, 200, 255))
        draw.text((10, self.h - 22), f"t = {t:5.1f} s", font=self.small, fill=(200, 200, 200))
        return np.asarray(img)

    def close(self) -> None:
        self.renderer.close()


def render_video(path: Path, reference: np.ndarray, robot: np.ndarray, instructions: list[dict] = (),
                 width: int = 640, height: int = 480,
                 labels: tuple[str, str] = ("reference", "controller in MuJoCo")) -> None:
    """reference and robot: qpos [T, 36] at 30 fps; instructions (optional overlay): {"text", "start", "end"} in
    seconds; labels: titles of the left and right views."""
    import imageio

    writer = imageio.get_writer(str(path), fps=FPS, codec="libx264", quality=8, pixelformat="yuv420p",
                                macro_block_size=1)
    r = SideBySide(width, height)
    try:
        for k in range(min(len(reference), len(robot))):
            t = k / FPS
            active = [e["text"] for e in instructions if float(e["start"]) <= t < float(e["end"])]
            writer.append_data(r.frame(reference[k], robot[k], t, active, labels))
    finally:
        writer.close()
        r.close()
