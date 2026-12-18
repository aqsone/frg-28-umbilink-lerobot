import tempfile
import threading
from pathlib import Path
from typing import ClassVar

import cv2
import imageio.v2 as imageio
import numpy as np
import torch


def _to_uint8_rgb(img_tensor: torch.Tensor, size: int = 256) -> np.ndarray:
    img = img_tensor.detach().cpu()
    if img.ndim == 4:
        img = img[0]
    if img.shape[0] == 3:  # CHW -> HWC
        img = img.permute(1, 2, 0)
    arr = img.numpy()
    if arr.dtype != np.uint8:
        arr = np.clip(arr * (255.0 if arr.max() <= 1.5 else 1.0), 0, 255).astype(
            np.uint8
        )
    return cv2.resize(arr, (size, size), interpolation=cv2.INTER_NEAREST)


class EpisodeVideoRecorder:
    """Enregistre et annote 1 épisode tous les `every_n_episodes` puis l'envoie sur MLflow."""

    GRIPPER_LABELS: ClassVar[dict[int, str]] = {0: "CLOSE", 1: "STAY", 2: "OPEN"}

    def __init__(self, logger, every_n_episodes: int = 20, fps: int = 10):
        self.logger = logger
        self.every_n_episodes = every_n_episodes
        self.fps = fps
        self.episode_idx = 0
        self.frames: list[np.ndarray] = []

    @property
    def active(self) -> bool:
        return self.logger is not None and (
            self.episode_idx % self.every_n_episodes == 0
        )

    def add_step(
        self,
        front: torch.Tensor,
        wrist: torch.Tensor,
        action: np.ndarray,
        is_intervention: bool,
        reward: float,
        q_value: float | None = None,
    ):
        if not self.active:
            return

        f_img = _to_uint8_rgb(front, 256)
        w_img = _to_uint8_rgb(wrist, 256)
        top = np.concatenate([f_img, w_img], axis=1)  # 256 x 512

        # Couleur de bordure en RGB : Vert (succès) > Rouge (humain) > Bleu (RL)
        if reward > 0.5:
            color = (40, 200, 80)
        elif is_intervention:
            color = (220, 50, 50)
        else:
            color = (50, 130, 230)
        cv2.rectangle(top, (0, 0), (511, 255), color, 4)

        # Bandeau HUD en bas (90 x 512)
        hud = np.full((90, 512, 3), 24, dtype=np.uint8)
        step_i = len(self.frames)
        mode_txt = "HUMAN" if is_intervention else "RL"
        cv2.putText(
            hud,
            f"Ep {self.episode_idx} | t={step_i:03d} | {mode_txt}",
            (10, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            color,
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            hud,
            f"Rew: {reward:.1f}"
            + (f" | Q: {q_value:.2f}" if q_value is not None else ""),
            (10, 52),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (220, 220, 220),
            1,
            cv2.LINE_AA,
        )

        dx, dy, dz = float(action[0]), float(action[1]), float(action[2])
        grip_idx = round(float(action[3])) if len(action) > 3 else 1
        grip_txt = self.GRIPPER_LABELS.get(grip_idx, str(grip_idx))
        cv2.putText(
            hud,
            f"dXYZ: ({dx:+.2f}, {dy:+.2f}, {dz:+.2f})",
            (10, 78),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (180, 180, 180),
            1,
            cv2.LINE_AA,
        )

        # Indicateur visuel XY (cercle + flèche) et Z (barre verticale)
        cx, cy, r = 340, 45, 30
        cv2.circle(hud, (cx, cy), r, (90, 90, 90), 1)
        tip = (int(cx + np.clip(dy, -1, 1) * r), int(cy - np.clip(dx, -1, 1) * r))
        cv2.arrowedLine(hud, (cx, cy), tip, color, 2, tipLength=0.35)

        zx = 395
        cv2.line(hud, (zx, 15), (zx, 75), (90, 90, 90), 3)
        zy = int(45 - np.clip(dz, -1, 1) * 30)
        cv2.line(hud, (zx, 45), (zx, zy), color, 4)

        # État pince à droite
        cv2.putText(
            hud,
            "GRIP:",
            (425, 34),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (180, 180, 180),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            hud,
            grip_txt,
            (425, 62),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (255, 220, 80),
            2,
            cv2.LINE_AA,
        )

        self.frames.append(np.concatenate([top, hud], axis=0))

    def end_episode(self):
        ep = self.episode_idx
        self.episode_idx += 1
        if not self.frames:
            return

        frames_to_save = self.frames
        self.frames = []

        def _encode_and_upload():
            tmp_path = Path(tempfile.gettempdir()) / f"hilserl_ep_{ep:04d}.mp4"
            try:
                imageio.mimsave(
                    tmp_path,
                    frames_to_save,
                    fps=self.fps,
                    codec="libx264",
                    output_params=["-pix_fmt", "yuv420p"],
                )
                self.logger.log_video(str(tmp_path), step=ep, mode="train")
            finally:
                tmp_path.unlink(missing_ok=True)

        # Encodage et upload en arrière-plan pour ne jamais bloquer le Learner
        threading.Thread(target=_encode_and_upload, daemon=True).start()
