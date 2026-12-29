"""Save and restore everything a training run needs to continue exactly."""

import os
import random
from pathlib import Path

import numpy as np
import torch


def save_checkpoint(path, *, step, config, **stateful):
    """Write a checkpoint. `stateful` holds objects with a state_dict()."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {
        "step": step,
        "config": config,
        "objects": {name: obj.state_dict() for name, obj in stateful.items()},
        "rng": {
            "python": random.getstate(),
            "numpy": np.random.get_state(legacy=True),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all(),
        },
    }
    # Write then rename, so an interrupted save can't destroy the last good one.
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def load_checkpoint(path, **stateful):
    """Restore objects and random state in place. Returns (step, config).

    Only load checkpoints made by this project: this unpickles the file.
    """
    state = torch.load(path, map_location="cpu", weights_only=False)
    for name, obj in stateful.items():
        obj.load_state_dict(state["objects"][name])
    rng = state["rng"]
    random.setstate(rng["python"])
    np.random.set_state(rng["numpy"])
    torch.set_rng_state(rng["torch"])
    torch.cuda.set_rng_state_all(rng["cuda"])
    return state["step"], state["config"]
