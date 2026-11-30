import functools
import itertools
import os
import pathlib
import re
import sys
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence

from pytorch_lightning.callbacks import TQDMProgressBar
import torch


def make_build_fn(pymodule_name: str, group_name: str):
    """Decorator for build functions.

    Automatically calls classes/functions in the decorated build function's module.
    """

    def decorator(wrapped_fn: Callable):
        @functools.wraps(wrapped_fn)
        def build_fn(
            config, name: Optional[str] = None, default_name: Optional[str] = None, **kwargs
        ):
            if config is None:
                raise ValueError(f"No config specified while building {group_name}")
            name = name or config.get("name") or default_name
            if name is None:
                raise ValueError(f"No name specified while building {group_name}")

            # Build modules with special handling
            module = wrapped_fn(config, name, **kwargs)

            # Build modules which do not need special handling
            if module is None:
                cls = get_class_by_name(pymodule_name, name)
                if cls is not None:
                    module = cls(**config_as_kwargs(config), **kwargs)
                else:
                    raise ValueError(f"Unknown {group_name} `{name}`")

            return module

        return build_fn

    return decorator


def get_class_by_name(module_name: str, name: str):
    pymodule = sys.modules[module_name]
    if name in pymodule.__dict__:
        return pymodule.__dict__[name]
    else:
        return None


def config_as_kwargs(
    config, to_filter: Optional[Iterable[str]] = None, defaults: Dict[str, Any] = None
) -> Dict[str, Any]:
    """Build kwargs for constructor from config dictionary."""
    always_filter = ("name",)
    if to_filter:
        to_filter = tuple(itertools.chain(always_filter, to_filter))
    else:
        to_filter = always_filter
    if defaults:
        # Defaults come first such that they can be overwritten by config
        to_iter = itertools.chain(defaults.items(), config.items())
    else:
        to_iter = config.items()
    return {k: v for k, v in to_iter if k not in to_filter}


def read_path(
    root: Any, path: Optional[str] = None, elements: Optional[List[str]] = None, error: bool = True
):
    if path is not None and elements is None:
        elements = path.split(".")
    elif path is None and elements is None:
        raise ValueError("`elements` and `path` can not both be `None`")

    current = root
    for elem in elements:
        if isinstance(current, Mapping):
            next = current.get(elem)
            if next is None:
                if not error:
                    return None
                if path is None:
                    path = ".".join(elements)
                raise ValueError(
                    f"Can not use element {elem} of path `{path}` to access into "
                    f"dictionary. Available options are {', '.join(list(current))}"
                )
        elif isinstance(current, Sequence):
            try:
                index = int(elem)
            except ValueError:
                if not error:
                    return None
                if path is None:
                    path = ".".join(elements)
                raise ValueError(
                    f"Element {elem} of path `{path}` can not be converted to index into sequence."
                ) from None

            try:
                next = current[index]
            except IndexError:
                if not error:
                    return None
                if path is None:
                    path = ".".join(elements)
                raise ValueError(
                    f"Can not use element {elem} of path `{path}` to access into "
                    f"sequence of length {len(current)}"
                ) from None
        elif hasattr(current, elem):
            next = getattr(current, elem)
        else:
            if not error:
                return None
            if path is None:
                path = ".".join(elements)
            raise ValueError(
                f"Can not handle datatype {type(current)} at element " f"{elem} of path `{path}`"
            )

        current = next

    return current


def get_rank() -> int:
    """Get rank of process.

    From pytorch lightning.
    """
    # SLURM_PROCID can be set even if SLURM is not managing the multiprocessing,
    # therefore LOCAL_RANK needs to be checked first
    rank_keys = ("RANK", "LOCAL_RANK", "SLURM_PROCID", "JSM_NAMESPACE_RANK")
    for key in rank_keys:
        rank = os.environ.get(key)
        if rank is not None:
            return int(rank)
    return 0


def _checkpoint_step(checkpoint_path: pathlib.Path) -> Optional[int]:
    stem = checkpoint_path.stem

    match = re.search(r"(?:^|[-_])step=(\d+)(?:$|[-_])", stem)
    if match is not None:
        return int(match.group(1))

    if stem.isdigit():
        return int(stem)

    matches = re.findall(r"(\d+)", stem)
    if matches:
        return int(matches[-1])

    return None


def find_last_checkpoint(log_path: pathlib.Path) -> Optional[pathlib.Path]:
    checkpoints = list(log_path.glob("**/*.ckpt"))
    if not checkpoints:
        return None

    checkpoints_with_steps = [
        (checkpoint, _checkpoint_step(checkpoint)) for checkpoint in checkpoints
    ]
    checkpoints_with_explicit_steps = [
        (checkpoint, step)
        for checkpoint, step in checkpoints_with_steps
        if step is not None
    ]
    if checkpoints_with_explicit_steps:
        return max(
            checkpoints_with_explicit_steps,
            key=lambda item: (item[1], os.path.getmtime(item[0])),
        )[0]

    return max(checkpoints, key=os.path.getmtime)


class K8sProgressBar(TQDMProgressBar):
    """
    Progress bar driven by optimizer/global steps rather than micro-batches.

    - Advances only when trainer.global_step changes
    - Resets ETA after the first batch to discard torch.compile()/startup overhead
    - Uses a fixed width for K8s logs
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._last_seen_global_step = None
        self._eta_reset_done = False

    def init_train_tqdm(self):
        bar = super().init_train_tqdm()
        bar.disable = False
        bar.dynamic_ncols = False
        bar.ncols = 100
        return bar

    def init_validation_tqdm(self):
        bar = super().init_validation_tqdm()
        bar.disable = False
        bar.dynamic_ncols = False
        bar.ncols = 100
        return bar

    def _total_optimizer_steps(self, trainer):
        if trainer.max_steps is not None and trainer.max_steps > 0:
            return trainer.max_steps
        return trainer.estimated_stepping_batches

    def on_train_epoch_start(self, trainer, pl_module):
        # Let Lightning create/reset the bar first
        super().on_train_epoch_start(trainer, pl_module)

        if self.train_progress_bar is None:
            return

        # Reconfigure the train bar to mean "optimizer steps over the whole run"
        total_steps = self._total_optimizer_steps(trainer)
        self.train_progress_bar.total = total_steps
        self.train_progress_bar.n = trainer.global_step
        self.train_progress_bar.initial = trainer.global_step
        self.train_progress_bar.set_description("Training")
        self.train_progress_bar.refresh()

        # Keep our cache aligned with what is currently displayed
        self._last_seen_global_step = trainer.global_step

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if self.train_progress_bar is None:
            return

        current_step = trainer.global_step

        # One-time ETA reset after batch 0 finishes, to discard compile/startup cost.
        # Do this before the "no-op if unchanged" return, because batch 0 usually
        # completes with global_step still at 0 under gradient accumulation.
        if not self._eta_reset_done and trainer.current_epoch == 0 and batch_idx == 0:
            total_steps = self._total_optimizer_steps(trainer)
            self.train_progress_bar.reset(total=total_steps)
            self.train_progress_bar.n = current_step
            self.train_progress_bar.initial = current_step
            self.train_progress_bar.refresh()
            self._eta_reset_done = True
            self._last_seen_global_step = current_step

        # Do nothing unless optimizer/global step actually changed
        if current_step == self._last_seen_global_step:
            return

        # Refresh only on real optimizer-step progress
        self.train_progress_bar.n = current_step
        self.train_progress_bar.set_postfix(self.get_metrics(trainer, pl_module))
        self.train_progress_bar.refresh()

        self._last_seen_global_step = current_step


def get_device() -> torch.device:
    """Best available device: CUDA, then Apple MPS, then CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
