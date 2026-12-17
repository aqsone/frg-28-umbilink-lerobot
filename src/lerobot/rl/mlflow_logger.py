"""Implement LeRobot's existing logger interface using MLflow, without a W&B run."""

import math
import os
import re
import threading
import time
from collections import deque
from numbers import Real
from pathlib import Path
from typing import ClassVar

from mlflow.entities import Metric
from mlflow.tracking import MlflowClient


def metric_key(key: str) -> str:
    # LeRobot emits names containing brackets, which MLflow does not accept.
    return re.sub(r"[^a-zA-Z0-9_./ -]", "_", key)


class MLflowLogger:
    """Use explicit run IDs so actor and optimization steps can be logged separately.

    The learner must use the tutorial's thread concurrency. A client per logger
    avoids MLflow's process-global active-run state.
    """

    instances: ClassVar[list["MLflowLogger"]] = []

    KEEP_METRICS: ClassVar[set[str]] = {
        "Episode",  # Essential for track with MLFLOW_RUN_ID
        "Episodic reward",
        "Intervention rate",
        # "Intervention count",
        "loss_actor",
        "loss_critic",
        "loss_discrete_critic",
        "temperature",
    }

    def __init__(self, cfg):
        self.cfg = cfg.wandb
        self.client = MlflowClient(tracking_uri=os.environ["MLFLOW_TRACKING_URI"])
        name = "frg-aqsbe-umbilink"
        experiment = self.client.get_experiment_by_name(name)
        experiment_id = (
            experiment.experiment_id
            if experiment
            else self.client.create_experiment(name)
        )
        # Resume in MLflow is explicit; a new launch otherwise creates a new run.
        self.run_id = os.environ.get("MLFLOW_RUN_ID")
        self.episode = 0
        if self.run_id:
            run = self.client.get_run(self.run_id)
            if run.info.experiment_id != experiment_id:
                raise ValueError("MLFLOW_RUN_ID belongs to a different experiment")
            self.episode = int(
                run.data.metrics.get("train/Interaction step/Episode", 0)
            )
            self.client.update_run(self.run_id, status="RUNNING")
        else:
            self.run_id = self.client.create_run(
                experiment_id,
                tags={
                    "mlflow.runName": cfg.job_name or "hilserl",
                    "framework": "lerobot-hilserl",
                },
            ).info.run_id
        self.lock = threading.Lock()
        self.pending = deque()
        self.closed = False
        self.instances.append(self)
        self.client.log_dict(self.run_id, cfg.to_dict(), "config.json")
        self.client.log_param(
            self.run_id,
            "lerobot_revision",
            Path("lerobot-revision.txt").read_text().strip(),
        )
        print(f"MLflow run: {self.run_id}", flush=True)

    def log_dict(self, d: dict, step=None, mode="train", custom_step_key=None):
        if mode not in {"train", "eval"}:
            raise ValueError(mode)
        if step is None and custom_step_key is None:
            raise ValueError("Either step or custom_step_key is required")
        if (
            mode == "train"
            and custom_step_key == "Interaction step"
            and "Episodic reward" in d
        ):
            with self.lock:
                self.episode += 1
                d = {**d, "Episode": self.episode}
            self.log_dict(
                {
                    key: d[key]
                    for key in (
                        "Episode",
                        "Episodic reward",
                        "Episode intervention",
                        "Intervention count",
                        "Intervention rate",
                    )
                    if key in d
                },
                mode=mode,
                custom_step_key="Episode",
            )
        log_step = int(d[custom_step_key] if custom_step_key is not None else step)
        # Distinct axes prevent interaction and optimization values sharing a series.
        prefix = f"{mode}/{custom_step_key}" if custom_step_key else mode
        timestamp = int(time.time() * 1000)
        metrics = [
            Metric(metric_key(f"{prefix}/{key}"), float(value), timestamp, log_step)
            for key, value in d.items()
            if key != custom_step_key
            and key in self.KEEP_METRICS
            and isinstance(value, Real)
            and math.isfinite(float(value))
        ]
        if metrics:
            with self.lock:
                self.pending.append(
                    self.client.log_batch(
                        self.run_id, metrics=metrics, synchronous=False
                    )
                )
                if len(self.pending) > 256:
                    self.pending.popleft().wait()

    def log_policy(self, checkpoint_dir):
        if not self.cfg.disable_artifact:
            checkpoint_dir = Path(checkpoint_dir)
            self.client.log_artifacts(
                self.run_id,
                str(checkpoint_dir),
                artifact_path=f"checkpoints/{checkpoint_dir.name}",
            )

    def log_video(self, video_path, step, mode="train"):
        self.client.log_artifact(
            self.run_id, str(video_path), artifact_path=f"{mode}/videos/{step}"
        )

    def close(self, status="FINISHED"):
        with self.lock:
            if not self.closed:
                try:
                    while self.pending:
                        self.pending.popleft().wait()
                except Exception:
                    self.client.set_terminated(self.run_id, status="FAILED")
                    self.closed = True
                    raise
                else:
                    self.client.set_terminated(self.run_id, status=status)
                    self.closed = True
