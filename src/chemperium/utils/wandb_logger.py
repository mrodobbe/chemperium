"""Optional Weights & Biases logging for Chemperium training loops.

All functions are no-ops when ``inp.wandb`` is False or when the ``wandb``
package is not installed, so call sites can invoke them unconditionally.
"""

from __future__ import annotations

import logging
import os
import re
from typing import Any, List, Mapping, Optional, Union

from chemperium.inp import InputArguments
from chemperium.data.load_test_data import TestInputArguments

logger = logging.getLogger("chemperium.wandb")

try:
    import wandb as _wandb  # type: ignore
    # A directory named "wandb" on sys.path (e.g. W&B's own run folder in the working directory) imports as an empty
    # namespace package; only the real library counts, otherwise log_metrics() would fail on `_wandb.run`.
    _WANDB_AVAILABLE = hasattr(_wandb, "init")
except ImportError:
    _wandb = None
    _WANDB_AVAILABLE = False


InpLike = Union[InputArguments, TestInputArguments]


def _enabled(inp: InpLike) -> bool:
    """Return ``True`` when W&B logging should be active for this run.

    Args:
        inp: Configuration object exposing an optional ``wandb`` flag.

    Returns:
        ``True`` iff the user requested ``--wandb`` and the ``wandb``
        package is importable.
    """
    return bool(getattr(inp, "wandb", False)) and _WANDB_AVAILABLE


_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._+-]+")


def _slug(value: str, max_len: int = 32) -> str:
    """Collapse arbitrary text into a short, filesystem/W&B-friendly slug."""
    cleaned = _SAFE_NAME_RE.sub("_", str(value)).strip("_")
    return cleaned[:max_len] if len(cleaned) > max_len else cleaned


def _property_slug(inp: InpLike) -> Optional[str]:
    """Derive a short, W&B-safe slug from the configured property/properties.

    A single property keeps its slugified name; two properties are joined
    with ``+``; longer lists are summarised as ``a+b+Nmore``.

    Args:
        inp: Configuration exposing a ``property`` attribute (string or
            iterable of strings).

    Returns:
        A short slug, or ``None`` if no property is configured.
    """
    prop = getattr(inp, "property", None)
    if prop is None:
        return None
    if isinstance(prop, str):
        names: List[str] = [prop]
    else:
        try:
            names = [str(p) for p in prop]
        except TypeError:
            return _slug(str(prop))
    if not names:
        return None
    if len(names) <= 2:
        return _slug("+".join(names))
    return _slug(f"{names[0]}+{names[1]}+{len(names) - 2}more")


def _variant_tags(inp: InpLike) -> List[str]:
    """Compact architecture/mode markers (e.g. 'fusion-concat', 'distill')."""
    tags: List[str] = []
    if getattr(inp, "fusion", False):
        ftype = _slug(getattr(inp, "fusion_type", "") or "concat", max_len=16)
        tags.append(f"fusion-{ftype}" if ftype else "fusion")
    if getattr(inp, "distill", False):
        tags.append("distill")
    fingerprint = getattr(inp, "fingerprint", None)
    if fingerprint:
        tags.append(f"fp-{_slug(fingerprint, max_len=16)}")
    return tags


def default_run_name(inp: InpLike, suffix: Optional[str] = None) -> str:
    """Build a descriptive W&B run name from an :class:`InputArguments`.

    Format: ``<save_dir>_<property>_<2d|3d>[_<task>][_<variants>][_<suffix>]``.

    The save_dir basename anchors the name to a specific experiment directory,
    so multiple runs sharing a save_dir cluster naturally on the W&B dashboard.
    Suffixes (``fold_3``, ``trial_12``, ``hpo``) disambiguate sub-runs within
    that experiment.
    """
    parts: List[str] = []

    save_dir = getattr(inp, "save_dir", None)
    if save_dir:
        parts.append(_slug(os.path.basename(os.path.normpath(save_dir))))
    else:
        parts.append("chemperium")

    prop = _property_slug(inp)
    if prop:
        parts.append(prop)

    if getattr(inp, "include_3d", False):
        parts.append("3d")
    else:
        parts.append("2d")

    task_type = getattr(inp, "task_type", None)
    if task_type and task_type != "regression":
        parts.append(_slug(task_type, max_len=12))

    parts.extend(_variant_tags(inp))

    if suffix:
        parts.append(_slug(suffix, max_len=24))

    return "_".join(p for p in parts if p)


def _resolve_run_name(inp: InpLike, override: Optional[str], suffix: Optional[str]) -> Optional[str]:
    """Pick the most specific name available, with optional suffix tacked on."""
    if override:
        return f"{override}_{_slug(suffix, max_len=24)}" if suffix else override
    user_name = getattr(inp, "wandb_run_name", None)
    if user_name:
        return f"{user_name}_{_slug(suffix, max_len=24)}" if suffix else user_name
    return default_run_name(inp, suffix=suffix)


def init_wandb(
    inp: InpLike,
    run_name: Optional[str] = None,
    group: Optional[str] = None,
    job_type: Optional[str] = None,
    extra_config: Optional[Mapping[str, Any]] = None,
    suffix: Optional[str] = None,
) -> Optional[Any]:
    """Start a W&B run if enabled; otherwise return None.

    Args:
        inp: InputArguments with wandb fields.
        run_name: Override for the run name. Falls back to ``inp.wandb_run_name``
            then to :func:`default_run_name`.
        group: Optional group name (used to cluster ensemble folds).
        job_type: Optional job type (e.g. "train", "fold", "fusion").
        extra_config: Extra config key-values to log alongside ``inp``.
        suffix: Appended to the resolved name (e.g. ``"fold_3"``).

    Returns:
        The active wandb Run, or None if disabled.
    """
    if not getattr(inp, "wandb", False):
        return None
    if not _WANDB_AVAILABLE:
        logger.warning("wandb logging requested but the 'wandb' package is not installed")
        return None

    name = _resolve_run_name(inp, run_name, suffix)

    if group is None:
        save_dir = getattr(inp, "save_dir", None)
        group = os.path.basename(os.path.normpath(save_dir)) if save_dir else None

    config = {k: v for k, v in vars(inp).items() if _is_jsonable(v)}
    if extra_config:
        config.update(extra_config)

    return _wandb.init(
        project=getattr(inp, "wandb_project", "chemperium") or "chemperium",
        entity=getattr(inp, "wandb_entity", None),
        name=name,
        group=group,
        job_type=job_type,
        tags=getattr(inp, "wandb_tags", None),
        config=config,
        reinit=True,
    )


def log_metrics(
    metrics: Mapping[str, Any],
    step: Optional[int] = None,
    inp: Optional[InpLike] = None,
) -> None:
    """Log metrics to the active W&B run if any."""
    if inp is not None and not _enabled(inp):
        return
    if not _WANDB_AVAILABLE or _wandb.run is None:
        return
    _wandb.log(dict(metrics), step=step)


def finish_wandb(inp: Optional[InpLike] = None) -> None:
    """Finalize the active W&B run if any."""
    if inp is not None and not _enabled(inp):
        return
    if not _WANDB_AVAILABLE or _wandb.run is None:
        return
    _wandb.finish()


class _PerTrialWandbCallback:
    """Optuna study callback that logs each completed trial as a named W&B run.

    Replaces ``optuna_integration.wandb.WeightsAndBiasesCallback``: that class
    leaves ``name=None`` on each trial's ``wandb.init``, so wandb falls back
    to its random "adjective-noun-N" generator. Here we always assign a
    descriptive name like ``<experiment>_<prop>_<mode>_trial_<n>`` so trials
    are easy to identify on the dashboard.
    """

    def __init__(self, inp: InpLike, metric_name: str, base_kwargs: Mapping[str, Any]) -> None:
        """Initialize the per-trial W&B callback.

        Args:
            inp: :class:`InputArguments` driving the run naming.
            metric_name: Name to log the trial's objective value under in
                W&B.
            base_kwargs: Common ``wandb.init`` kwargs (project, entity,
                group, tags, config) shared across every trial.
        """
        self._inp = inp
        self._metric_name = metric_name
        self._base_kwargs = dict(base_kwargs)

    def __call__(self, study: Any, trial: Any) -> None:
        """Log the just-completed trial as its own W&B run.

        Skips pruned or failed trials. Trial parameters are merged into
        the W&B run config, and ``trial.user_attrs`` numeric fields are
        logged as metrics alongside the objective value.

        Args:
            study: The active Optuna study.
            trial: The trial that triggered this callback.
        """
        if not _WANDB_AVAILABLE:
            return
        try:
            import optuna  # type: ignore
            if trial.state != optuna.trial.TrialState.COMPLETE:
                return
        except ImportError:
            return

        kwargs = dict(self._base_kwargs)
        kwargs["name"] = _resolve_run_name(self._inp, None, suffix=f"trial_{trial.number}")
        kwargs.setdefault("group", getattr(study, "study_name", None))
        kwargs["reinit"] = True

        config = dict(kwargs.get("config") or {})
        config.update(trial.params)
        config["trial_number"] = trial.number
        config["study_name"] = getattr(study, "study_name", None)
        kwargs["config"] = config

        run = _wandb.init(**kwargs)
        try:
            metrics: dict = {}
            if trial.value is not None:
                metrics[self._metric_name] = float(trial.value)
            for key, value in (trial.user_attrs or {}).items():
                if isinstance(value, (int, float, bool)):
                    metrics[key] = value
            if metrics:
                run.log(metrics)
        finally:
            run.finish()


def make_optuna_wandb_callback(
    inp: InpLike,
    metric_name: str,
    extra_kwargs: Optional[Mapping[str, Any]] = None,
) -> Optional[Any]:
    """Build an Optuna callback that logs each trial as a named W&B run.

    Returns None if wandb logging is disabled, so call sites can do
    ``callbacks = [...] + [cb for cb in [make_...] if cb]``.

    Args:
        inp: InputArguments with wandb fields.
        metric_name: Name to assign to the objective value in W&B.
        extra_kwargs: Extra fields merged into the per-trial ``wandb.init`` call.
    """
    if not _enabled(inp):
        return None

    save_dir = getattr(inp, "save_dir", None)
    base_kwargs: dict = {
        "project": getattr(inp, "wandb_project", "chemperium") or "chemperium",
        "entity": getattr(inp, "wandb_entity", None),
        "group": getattr(inp, "study_name", None) or (
            os.path.basename(os.path.normpath(save_dir)) if save_dir else None
        ),
        "job_type": "optuna_trial",
        "tags": getattr(inp, "wandb_tags", None),
    }
    inp_config = {k: v for k, v in vars(inp).items() if _is_jsonable(v)}
    base_kwargs["config"] = inp_config
    if extra_kwargs:
        base_kwargs.update(extra_kwargs)

    return _PerTrialWandbCallback(inp, metric_name=metric_name, base_kwargs=base_kwargs)


def _is_jsonable(value: Any) -> bool:
    """Return ``True`` when ``value`` can be encoded by ``json.dumps``.

    Recurses into lists, tuples, and dicts (string keys only). Used to
    filter :class:`InputArguments` attributes before stashing them in a
    W&B run's config.

    Args:
        value: Arbitrary object to test.

    Returns:
        ``True`` iff ``value`` is JSON-serialisable using only built-in
        primitives and containers.
    """
    if value is None or isinstance(value, (bool, int, float, str)):
        return True
    if isinstance(value, (list, tuple)):
        return all(_is_jsonable(v) for v in value)
    if isinstance(value, dict):
        return all(isinstance(k, str) and _is_jsonable(v) for k, v in value.items())
    return False
