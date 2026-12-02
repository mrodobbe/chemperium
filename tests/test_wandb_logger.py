"""Tests for the optional W&B logging helpers."""

import importlib
import sys
import types


class TestWandbAvailability:
    """W&B only counts as available when the real library is importable."""

    def test_wandb_namespace_package_not_available(self, monkeypatch):
        """A directory called `wandb` on sys.path (an empty namespace package) must not count as W&B."""
        import chemperium.utils.wandb_logger as wl

        monkeypatch.setitem(sys.modules, "wandb", types.ModuleType("wandb"))  # no `init`, like a namespace package
        try:
            wl = importlib.reload(wl)
            assert wl._WANDB_AVAILABLE is False
            wl.log_metrics({"loss": 1.0})  # must be a no-op, not an AttributeError on `wandb.run`
        finally:
            monkeypatch.undo()
            importlib.reload(wl)
