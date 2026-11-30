"""Weights & Biases helpers for the CLEVRER VQA experiment.

Runs are disabled by default (no W&B account needed); pass mode="online" (or "offline") to log.
"""

import json
import pathlib
from typing import Optional

PROJECT = "unislot-vqa"
ENTITY = None  # W&B default entity of the logged-in user
RUN_FILE = "wandb_run.json"


def init_wandb(
    mode: str,
    name: str,
    job_type: str,
    config: dict,
    run_dir: Optional[pathlib.Path] = None,
    project: str = PROJECT,
    entity: Optional[str] = ENTITY,
    group: Optional[str] = None,
):
    """Start a W&B run, or return None if mode is "disabled".

    If `run_dir` is given, the run id is stored there and an existing run is resumed
    (as in unislot/train.py), so a restarted job continues the same W&B run.
    """
    if mode == "disabled":
        return None
    import wandb

    run_id = None
    run_file = run_dir / RUN_FILE if run_dir is not None else None
    if run_file is not None and run_file.is_file():
        run_id = json.loads(run_file.read_text())["run_id"]
        print(f"Resuming W&B run {run_id}")

    run = wandb.init(
        project=project,
        entity=entity,
        name=name,
        job_type=job_type,
        group=group,
        config=config,
        mode=mode,
        dir=str(run_dir) if run_dir is not None else None,
        id=run_id,
        resume="allow" if run_id else None,
    )
    if run_file is not None and run_id is None:
        run_file.write_text(json.dumps({"run_id": run.id}))
    return run
