"""Unified extractor for learned molecular representations.

Provides :class:`UnifiedRepresentation`, a single entry point for pulling
intermediate activations out of any Chemperium model — standard MPNN/FFN,
distillation MPNN, fusion, or embedding FFN. Architecture is inferred
from the model directory via
:func:`chemperium.training.unified_predict.detect_model_type`.

This module is the representation-extraction counterpart to
:class:`chemperium.training.unified_predict.Predictor`: same dispatch
pattern, same sub-model reuse, same optional explicit overrides for fusion.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np
import numpy.typing as npt
import torch
import torch.nn as nn

from chemperium.model.mpnn import get_activation
from chemperium.training.unified_predict import detect_model_type

_COMMON_FC_LAYERS = ("readout", "penultimate", "all")


def _walk_fc_layers(
    mpnn: nn.Module,
    x_readout: torch.Tensor,
    layer: str,
    fc_layer_index: Optional[int] = None,
) -> torch.Tensor:
    """Walk an MPNN's FC stack from a readout tensor.

    Mirrors the loop in
    :meth:`chemperium.training.represent.Representation._extract_representation`
    so distillation models (which lack a wrapping Representation instance)
    can extract the same layers consistently.

    Args:
        mpnn: An ``MPNN`` instance already in ``eval`` mode.
        x_readout: Output of ``mpnn.encode(...)`` — already includes MFD
            concatenation if applicable.
        layer: ``"readout"``, ``"penultimate"``, or ``"all"``.
        fc_layer_index: If set, return the output of this specific FC layer
            (0-indexed). Overrides ``layer``.
    """
    if layer == "readout" and fc_layer_index is None:
        return x_readout

    x = x_readout
    all_reps: List[torch.Tensor] = [x_readout]

    for i, fc in enumerate(mpnn.fc_layers):
        x = fc(x)
        if mpnn.batch_norms is not None:
            x = mpnn.batch_norms[i](x)
        x = get_activation(mpnn.hidden_activation)(x)
        if mpnn.dropouts is not None:
            x = mpnn.dropouts[i](x)
        all_reps.append(x)
        if fc_layer_index is not None and i == fc_layer_index:
            return x

    if fc_layer_index is not None:
        raise ValueError(
            f"fc_layer_index {fc_layer_index} out of range; model has "
            f"{len(mpnn.fc_layers)} fc_layers (0-{len(mpnn.fc_layers) - 1})"
        )

    if layer == "penultimate":
        return all_reps[-1]
    if layer == "all":
        return torch.cat(all_reps, dim=1)
    return x_readout


class _HookCollector:
    """Context manager that captures named submodule activations.

    Registers forward / forward-pre hooks for the duration of the ``with``
    block and removes them on exit — even on exception. Captured tensors
    live in ``self.captured`` keyed by the caller-supplied name.
    """

    def __init__(self) -> None:
        """Initialize an empty hook collector with no registered hooks."""
        self.captured: Dict[str, torch.Tensor] = {}
        self._handles: List[Any] = []

    def watch_output(self, name: str, module: nn.Module) -> None:
        """Capture the output of ``module`` under key ``name``."""
        def hook(_mod: nn.Module, _inp: Any, out: torch.Tensor) -> None:
            """Forward hook that stores the module output under ``name``."""
            self.captured[name] = out.detach()
        self._handles.append(module.register_forward_hook(hook))

    def watch_input(self, name: str, module: nn.Module) -> None:
        """Capture the (first positional) input of ``module`` under key ``name``."""
        def pre_hook(_mod: nn.Module, inp: Tuple[torch.Tensor, ...]) -> None:
            """Forward pre-hook that stores ``inp[0]`` under ``name``."""
            self.captured[name] = inp[0].detach()
        self._handles.append(module.register_forward_pre_hook(pre_hook))

    def __enter__(self) -> "_HookCollector":
        return self

    def __exit__(self, *_args: Any) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()


class UnifiedRepresentation:
    """Unified extractor of learned representations across model architectures.

    Auto-detects the model type from the directory, loads sub-models once,
    and exposes a single :meth:`predict` that returns an array of activations
    at a named layer. Available layer names depend on the architecture — see
    :meth:`get_layer_info` for the list.

    Args:
        model_dir: Path to the saved model directory.
        dimension: ``"2d"`` or ``"3d"`` (affects standard-MPNN loading; other
            types infer from their config).
        device: Torch device override (``"cuda"`` / ``"cpu"``). Default: auto.
        model_type: Override auto-detection.
        mpnn_dir: Explicit MPNN sub-model path (fusion/embedding only).
        distill_model_dir: Explicit distilled sub-model path (fusion only).

    Example::

        >>> import chemperium as cp
        >>> rep = cp.Representation("./fusion_model")
        >>> smi, emb = rep.predict(["CCO"], layer="penultimate")
        >>> emb.shape
        (1, 512)
    """

    def __init__(
        self,
        model_dir: Optional[str] = None,
        *,
        dimension: str = "2d",
        device: Optional[str] = None,
        model_type: Optional[str] = None,
        mpnn_dir: Optional[str] = None,
        distill_model_dir: Optional[str] = None,
        # legacy positional kwargs (for backward compatibility with the old
        # chemperium.training.represent.Representation API):
        data_location: Optional[str] = None,
        layer: Optional[str] = None,
        fc_layer_index: Optional[int] = None,
    ) -> None:
        """Initialize the unified representation extractor.

        See the class docstring for a description of each argument. The
        ``data_location``, ``layer``, and ``fc_layer_index`` arguments are
        accepted for backward compatibility with the legacy
        :class:`chemperium.training.represent.Representation` signature
        — they are equivalent to ``model_dir`` plus default layer
        selection.

        Raises:
            ValueError: If ``model_type`` is provided but unrecognised.
        """
        # Legacy signature: `Representation(data_location=..., dimension=..., layer=...)`
        # still works — stash layer/fc_layer_index as instance defaults.
        if model_dir is None:
            model_dir = data_location
        self._default_layer: str = layer or "readout"
        self._default_fc_index: Optional[int] = fc_layer_index

        self.model_dir = str(model_dir) if model_dir is not None else None
        self.dimension = dimension

        # Auto-detect if a directory was given; otherwise fall through to
        # the standard path (preserves the old behavior where
        # ``data_location=None`` loaded the bundled COSMO model).
        if self.model_dir is None:
            self.model_type = "standard"
        else:
            self.model_type = model_type or detect_model_type(self.model_dir)

        self._device = torch.device(
            device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        )

        if self.model_type == "standard":
            self._init_standard()
        elif self.model_type == "distillation":
            self._init_distillation()
        elif self.model_type == "fusion":
            self._init_fusion(mpnn_dir=mpnn_dir, distill_model_dir=distill_model_dir)
        elif self.model_type == "embedding":
            self._init_embedding(mpnn_dir=mpnn_dir)
        else:
            raise ValueError(f"Unknown model_type '{self.model_type}'")

    # ------------------------------------------------------------------
    # Per-type init
    # ------------------------------------------------------------------

    def _init_standard(self) -> None:
        """Delegate to the original MPNN-only ``Representation`` class."""
        from chemperium.training.represent import Representation as _LegacyRep

        self._legacy = _LegacyRep(
            data_location=self.model_dir,
            dimension=self.dimension,  # type: ignore[arg-type]
            layer=self._default_layer,  # type: ignore[arg-type]
            fc_layer_index=self._default_fc_index,
        )
        self._num_fc_layers: int = self._legacy.num_fc_layers
        self._readout_size: int = self._legacy.representation_size
        self._fc_hidden_size: int = self._legacy.hidden_size

    def _init_distillation(self) -> None:
        """Wrap a :class:`DistilledPredictor` and cache its FC architecture.

        Reads the saved ``architecture`` block so :meth:`get_layer_info`
        can advertise the FC dimensions without instantiating a model.
        """
        from chemperium.training.distill_predict import DistilledPredictor

        self._distiller = DistilledPredictor(str(self.model_dir))
        arch = self._distiller.config["architecture"]
        self._num_fc_layers = int(arch.get("num_layers", 0))
        self._readout_size = int(arch.get("representation_size", 256))
        self._fc_hidden_size = int(arch.get("hidden_size", 512))
        self._embedding_dim: int = int(self._distiller.embedding_dim)

    def _init_embedding(self, *, mpnn_dir: Optional[str]) -> None:
        """Load an embedding-FFN model so the FFN can be hooked layer-wise.

        Builds the FFN head, loads (single or ensemble) weights, and
        keeps the wrapping legacy MPNN ``Representation`` for the readout
        feed.

        Args:
            mpnn_dir: Explicit pretrained MPNN directory. Falls back to
                ``config["embedding_dir"]`` when omitted.

        Raises:
            FileNotFoundError: If the MPNN directory cannot be located.
        """
        from chemperium.training.represent import Representation as _LegacyRep
        from chemperium.model.ffn import NeuralNetwork
        from chemperium.training.run import get_output_activation_by_task
        from chemperium.utils.safe_io import load_model_safe

        with open(os.path.join(str(self.model_dir), "model_config.json")) as f:
            self._emb_config = json.load(f)
        config = self._emb_config

        resolved_mpnn = mpnn_dir if (mpnn_dir and os.path.isdir(mpnn_dir)) \
            else config.get("embedding_dir", "")
        if not os.path.isdir(resolved_mpnn):
            raise FileNotFoundError(
                f"MPNN embedding directory not found: '{config.get('embedding_dir', '')}'. "
                "Pass mpnn_dir= explicitly."
            )

        embedding_layer = config.get("embedding_layer", "readout")
        self._mpnn_rep = _LegacyRep(
            data_location=resolved_mpnn, dimension="2d", layer=embedding_layer,
        )

        task_type = config.get("task_type", "regression")
        params = config["hyperparameters"]
        input_size = config["input_size"]
        property_names = config.get("input_args", {}).get("property") or []
        num_classes = config.get("num_classes")
        output_size = config.get("output_size")
        if output_size is None:
            # Source-of-truth order: explicit config > saved checkpoint shape > heuristic.
            is_ensemble_cfg = config.get("ensemble", False)
            if is_ensemble_cfg:
                ckpt_path = os.path.join(str(self.model_dir), "model_0.safetensors")
            else:
                ckpt_path = os.path.join(str(self.model_dir), "model.safetensors")
                if not os.path.exists(ckpt_path):
                    ckpt_path = os.path.join(str(self.model_dir), "model_0.safetensors")
            if os.path.exists(ckpt_path):
                from safetensors import safe_open
                with safe_open(ckpt_path, framework="pt") as f:
                    for key in f.keys():
                        if key.endswith("output_layer.weight"):
                            output_size = int(f.get_tensor(key).shape[0])
                            break
        if output_size is None:
            if task_type == "multiclass" and num_classes:
                output_size = int(num_classes)
            elif task_type in ("multilabel", "regression") and property_names:
                output_size = len(property_names)
            else:
                output_size = 1

        activation = get_output_activation_by_task(task_type)
        self._num_fc_layers = int(params["num_layers"])
        self._fc_hidden_size = int(params["hidden_size"])
        self._readout_size = int(input_size)

        def _make_model() -> nn.Module:
            """Construct a fresh FFN head from the embedding hyperparameters.

            Returns:
                Newly instantiated :class:`NeuralNetwork` on
                ``self._device``.
            """
            return NeuralNetwork(
                input_size=input_size,
                output_size=output_size,
                hidden_size=params["hidden_size"],
                num_layers=params["num_layers"],
                hidden_activation=params.get("hidden_activation", "LeakyReLU"),
                activation=activation,
                dropout=params.get("dropout", 0.0),
                batch_normalization=params.get("batch_normalization", False),
                l2=params.get("l2", 0.0),
                bias=params.get("bias", True),
            ).to(self._device)

        self._ffn_models: List[nn.Module] = _load_ensemble(
            str(self.model_dir), _make_model, load_model_safe,
            ensemble=config.get("ensemble", False),
            n_folds=config.get("n_folds", 10),
        )

    def _init_fusion(
        self, *, mpnn_dir: Optional[str], distill_model_dir: Optional[str],
    ) -> None:
        """Load a fusion model and both of its sub-models for hooking.

        Args:
            mpnn_dir: Explicit pretrained MPNN sub-model directory. Falls
                back to ``mpnn_model/`` subdir, then
                ``config["embedding_dir"]``.
            distill_model_dir: Explicit distilled sub-model directory.
                Falls back to ``distill_model/`` subdir, then a sibling
                directory, then ``config["distill_model_dir"]``.

        Raises:
            FileNotFoundError: If either sub-model cannot be located.
        """
        from chemperium.training.represent import Representation as _LegacyRep
        from chemperium.training.distill_predict import DistilledPredictor
        from chemperium.model.fusion import ConcatFusionModel, CrossAttentionFusionModel
        from chemperium.training.run import get_output_activation_by_task
        from chemperium.utils.safe_io import load_model_safe

        model_dir = str(self.model_dir)
        with open(os.path.join(model_dir, "model_config.json")) as f:
            self._fusion_config = json.load(f)
        config = self._fusion_config

        # Resolve MPNN directory (identical logic to Predictor._init_fusion)
        mpnn_resolved = mpnn_dir if (mpnn_dir and os.path.isdir(mpnn_dir)) \
            else os.path.join(model_dir, "mpnn_model")
        if not os.path.isdir(mpnn_resolved):
            mpnn_resolved = config.get("embedding_dir") \
                or config.get("input_args", {}).get("embedding_dir", "")
        if not os.path.isdir(mpnn_resolved):
            raise FileNotFoundError(
                "Fusion MPNN sub-model not found. Pass mpnn_dir= explicitly or "
                "place the MPNN model in a 'mpnn_model/' subdirectory."
            )

        # Resolve distill directory
        distill_resolved = distill_model_dir \
            if (distill_model_dir and os.path.isdir(distill_model_dir)) \
            else os.path.join(model_dir, "distill_model")
        if not os.path.isdir(distill_resolved):
            parent = os.path.dirname(model_dir.rstrip(os.sep))
            distill_resolved = os.path.join(parent, "distill_model")
        if not os.path.isdir(distill_resolved):
            distill_resolved = config.get("input_args", {}).get("distill_model_dir", "")
        if not os.path.isdir(distill_resolved):
            raise FileNotFoundError(
                "Fusion distilled sub-model not found. Pass distill_model_dir= "
                "explicitly or place it in a 'distill_model/' subdirectory."
            )

        self._mpnn_rep = _LegacyRep(data_location=mpnn_resolved, dimension="2d", layer="readout")
        self._distiller = DistilledPredictor(distill_resolved)

        params = config["hyperparameters"]
        mpnn_dim = int(config["mpnn_dim"])
        text_dim = int(config["text_dim"])
        fusion_type = config.get("fusion_type", "concat")
        use_logits = config.get("use_logits", False)
        self._fusion_use_logits = use_logits
        activation = "linear" if use_logits else get_output_activation_by_task(
            config.get("task_type", "binary"),
        )
        ModelClass = (
            CrossAttentionFusionModel
            if fusion_type == "cross_attention"
            else ConcatFusionModel
        )
        self._fusion_type = fusion_type
        self._projection_dim = int(params.get("projection_dim", 128))
        self._num_fc_layers = int(params["num_layers"])
        self._fc_hidden_size = int(params["hidden_size"])
        self._readout_size = mpnn_dim
        self._text_dim = text_dim

        def _make_model() -> nn.Module:
            """Construct a fresh fusion model from the saved hyperparameters.

            Returns:
                Newly instantiated fusion model on ``self._device``.
            """
            return ModelClass(
                mpnn_dim=mpnn_dim,
                text_dim=text_dim,
                projection_dim=self._projection_dim,
                hidden_size=params["hidden_size"],
                num_layers=params["num_layers"],
                output_size=1,
                hidden_activation=params["hidden_activation"],
                activation=activation,
                dropout=params["dropout"],
                l2=params["l2"],
                num_heads=params.get("num_heads", 4),
            ).to(self._device)

        self._fusion_models: List[nn.Module] = _load_ensemble(
            model_dir, _make_model, load_model_safe,
            ensemble=config.get("ensemble", False),
            n_folds=config.get("n_folds", 10),
        )

    # ------------------------------------------------------------------
    # Public introspection
    # ------------------------------------------------------------------

    @property
    def available_layers(self) -> List[str]:
        """Layer names accepted by :meth:`predict` for this model."""
        return sorted(self.get_layer_info().keys())

    def get_layer_info(self) -> Dict[str, int]:
        """Return a mapping of layer name → output dimension for this model."""
        if self.model_type == "standard":
            legacy_info = self._legacy.get_layer_info()
            # Strip non-integer metadata keys from the legacy helper.
            return {k: int(v) for k, v in legacy_info.items()
                    if isinstance(v, int) and k not in ("num_fc_layers",)}
        if self.model_type == "distillation":
            info: Dict[str, int] = {
                "readout": self._readout_size,
                "penultimate": self._fc_hidden_size if self._num_fc_layers else self._readout_size,
                "output": self._embedding_dim,
                "text_embedding": self._embedding_dim,
            }
            for i in range(self._num_fc_layers):
                info[f"fc_{i}"] = self._fc_hidden_size
            info["all"] = (
                self._readout_size + self._fc_hidden_size * self._num_fc_layers
            )
            return info
        if self.model_type == "fusion":
            info = {
                "mpnn_readout": self._readout_size,
                "readout": self._readout_size,   # alias
                "text_embedding": self._text_dim,
                "mpnn_proj": self._projection_dim,
                "text_proj": self._projection_dim,
                "fused": (
                    2 * self._projection_dim
                    if self._fusion_type != "cross_attention"
                    else self._projection_dim
                ),
                "penultimate": self._fc_hidden_size,
            }
            for i in range(self._num_fc_layers):
                info[f"fc_{i}"] = self._fc_hidden_size
            return info
        if self.model_type == "embedding":
            info = {
                "mpnn_readout": self._readout_size,
                "readout": self._readout_size,  # alias
                "penultimate": self._fc_hidden_size,
            }
            for i in range(self._num_fc_layers):
                info[f"fc_{i}"] = self._fc_hidden_size
            return info
        raise ValueError(f"Unknown model_type '{self.model_type}'")

    # ------------------------------------------------------------------
    # Predict
    # ------------------------------------------------------------------

    def predict(
        self,
        smiles: Union[str, List[str]],
        *,
        xyz: Optional[Union[str, List[str]]] = None,
        layer: Optional[str] = None,
        fc_layer_index: Optional[int] = None,
        batch_size: int = 64,
    ) -> Tuple[List[str], npt.NDArray[np.float32]]:
        """Extract a learned representation at a named layer.

        Args:
            smiles: Single SMILES or list.
            xyz: XYZ strings (3D standard models only).
            layer: Layer name (see :attr:`available_layers`). Default is the
                layer passed at construction, or ``"readout"``.
            fc_layer_index: Integer FC-layer index override.
            batch_size: Inference batch size.

        Returns:
            ``(parsed_smiles, embeddings)`` where ``embeddings`` has shape
            ``(N, D)`` for the requested layer.
        """
        effective_layer = layer or self._default_layer
        effective_fc_index = (
            fc_layer_index if fc_layer_index is not None else self._default_fc_index
        )

        self._validate_layer(effective_layer, effective_fc_index)

        if isinstance(smiles, str):
            smiles = [smiles]

        if self.model_type == "standard":
            return self._predict_standard(
                smiles, xyz=xyz, layer=effective_layer,
                fc_layer_index=effective_fc_index,
            )
        if self.model_type == "distillation":
            return self._predict_distillation(
                smiles, layer=effective_layer,
                fc_layer_index=effective_fc_index, batch_size=batch_size,
            )
        if self.model_type == "fusion":
            return self._predict_fusion(
                smiles, layer=effective_layer,
                fc_layer_index=effective_fc_index, batch_size=batch_size,
            )
        if self.model_type == "embedding":
            return self._predict_embedding(
                smiles, layer=effective_layer,
                fc_layer_index=effective_fc_index, batch_size=batch_size,
            )
        raise ValueError(f"Unknown model_type '{self.model_type}'")

    def get_embeddings(
        self,
        smiles: Union[str, List[str]],
        *,
        xyz: Optional[Union[str, List[str]]] = None,
        layer: Optional[str] = None,
    ) -> npt.NDArray[np.float32]:
        """Convenience: return only the representation array."""
        _, emb = self.predict(smiles, xyz=xyz, layer=layer)
        return emb

    # ------------------------------------------------------------------
    # Predict — per-type implementations
    # ------------------------------------------------------------------

    def _predict_standard(
        self, smiles: List[str], *, xyz: Optional[Union[str, List[str]]],
        layer: str, fc_layer_index: Optional[int],
    ) -> Tuple[List[str], npt.NDArray[np.float32]]:
        """Delegate to the legacy MPNN representation extractor.

        Args:
            smiles: SMILES strings to encode.
            xyz: Optional XYZ coordinates for 3D MPNN models.
            layer: Layer name requested by the caller.
            fc_layer_index: Optional explicit FC layer index (overrides
                ``layer``).

        Returns:
            ``(parsed_smiles, embeddings)`` cast to ``float32``.
        """
        parsed, emb = self._legacy.predict(
            smiles, xyz=xyz, layer=layer, fc_layer_index=fc_layer_index,
        )
        return list(parsed), emb.astype(np.float32)

    def _predict_distillation(
        self, smiles: List[str], *,
        layer: str, fc_layer_index: Optional[int], batch_size: int,
    ) -> Tuple[List[str], npt.NDArray[np.float32]]:
        """Extract activations from a distillation MPNN.

        For ``layer in {"output", "text_embedding"}`` the wrapped
        :class:`DistilledPredictor` is used directly; otherwise the inner
        MPNN is encoded and the FC stack walked manually.

        Args:
            smiles: SMILES strings to encode.
            layer: Layer name requested by the caller.
            fc_layer_index: Optional explicit FC layer index (overrides
                ``layer``).
            batch_size: Inference batch size.

        Returns:
            ``(parsed_smiles, embeddings)`` averaged across ensemble
            members.
        """
        # Fast path: model's raw output = text embedding.
        if layer in ("output", "text_embedding") and fc_layer_index is None:
            emb = self._distiller.predict(smiles, batch_size=batch_size)
            return list(smiles), emb.astype(np.float32)

        # Otherwise: walk fc_layers manually.
        from chemperium.data.load_data import DataLoader as ChemperiumDataLoader
        from chemperium.data.load_test_data import read_csv, TestInputArguments
        from chemperium.molecule.batch import create_data_loader

        test_inp = TestInputArguments("2d")
        test_inp.property = ["dummy"]
        test_inp.save_dir = str(self.model_dir)
        test_inp.batch_size = batch_size

        df = read_csv(test_inp, smiles=smiles)

        dl = ChemperiumDataLoader(input_pars=test_inp, transfer=False, test=True, df=df)
        graphs = dl.graphs

        if not graphs:
            dim = self.get_layer_info().get(layer, self._readout_size)
            return [], np.empty((0, dim), dtype=np.float32)

        # Force model loading with a sample graph.
        if self._distiller._models is None:
            self._distiller._models = self._distiller._load_models(graphs[0])

        dummy_y = np.zeros((len(graphs), 1), dtype=np.float32)
        loader = create_data_loader(
            graphs, dummy_y, batch_size=batch_size, shuffle=False,
        )

        per_model_tensors: List[List[np.ndarray]] = []
        for model in self._distiller._models:
            per_batch: List[np.ndarray] = []
            with torch.no_grad():
                for batch in loader:
                    x_readout = self._encode_distill_batch(model, batch)
                    out = _walk_fc_layers(
                        model, x_readout, layer=layer,
                        fc_layer_index=fc_layer_index,
                    )
                    per_batch.append(out.cpu().numpy())
            per_model_tensors.append(
                np.concatenate(per_batch, axis=0) if per_batch else np.empty((0,))
            )

        stacked = np.stack(per_model_tensors, axis=0)
        emb = stacked.mean(axis=0).astype(np.float32)
        return list(dl.smiles), emb

    def _encode_distill_batch(
        self, model: nn.Module, batch: Tuple[Any, ...],
    ) -> torch.Tensor:
        """Run ``model.encode(...)`` on a single-molecule batch."""
        tensors = [t.to(self._device) for t in batch[:-1]]  # drop target
        return model.encode(*tensors)

    def _predict_fusion(
        self, smiles: List[str], *,
        layer: str, fc_layer_index: Optional[int], batch_size: int,
    ) -> Tuple[List[str], npt.NDArray[np.float32]]:
        """Extract activations from a fusion model with forward hooks.

        ``readout`` / ``mpnn_readout`` and ``text_embedding`` use fast
        sub-model shortcuts; all other layers run the fusion forward
        under :class:`_HookCollector` (``mpnn_proj``, ``text_proj``,
        ``fused``, ``fc_i``, ``penultimate``).

        Args:
            smiles: SMILES strings to encode.
            layer: Layer name requested by the caller.
            fc_layer_index: Optional explicit FC layer index (overrides
                ``layer``).
            batch_size: Inference batch size used by the distill / MPNN
                sub-models.

        Returns:
            ``(parsed_smiles, embeddings)`` averaged across fusion-model
            ensemble members.
        """
        # Shortcut: sub-model readouts / text embedding don't need fusion forward.
        if layer in ("readout", "mpnn_readout"):
            parsed, mpnn_emb = self._mpnn_rep.predict(smiles)
            return list(parsed), mpnn_emb.astype(np.float32)
        if layer == "text_embedding":
            emb = self._distiller.predict(smiles, batch_size=batch_size)
            return list(smiles), emb.astype(np.float32)

        # General path: run fusion forward with hooks.
        parsed, X_mpnn = self._mpnn_rep.predict(smiles)
        X_text = self._distiller.predict(smiles, batch_size=batch_size)

        mpnn_to_idx = {s: i for i, s in enumerate(parsed)}
        keep = [i for i, s in enumerate(smiles) if s in mpnn_to_idx]
        final_smiles = [smiles[i] for i in keep]
        X_mpnn_aligned = X_mpnn[[mpnn_to_idx[smiles[i]] for i in keep]]
        X_text_aligned = X_text[keep]

        if not final_smiles:
            dim = self.get_layer_info().get(layer, self._fc_hidden_size)
            return [], np.empty((0, dim), dtype=np.float32)

        mpnn_t = torch.FloatTensor(X_mpnn_aligned).to(self._device)
        text_t = torch.FloatTensor(X_text_aligned).to(self._device)

        per_model: List[np.ndarray] = []
        for m in self._fusion_models:
            per_model.append(
                self._run_fusion_hooked(m, mpnn_t, text_t, layer, fc_layer_index)
            )
        emb = np.mean(per_model, axis=0).astype(np.float32)
        return final_smiles, emb

    def _run_fusion_hooked(
        self, model: nn.Module, mpnn_t: torch.Tensor, text_t: torch.Tensor,
        layer: str, fc_layer_index: Optional[int],
    ) -> np.ndarray:
        """Forward a fusion model with hooks; return the requested activation."""
        with _HookCollector() as hooks:
            hooks.watch_output("mpnn_proj", model.mpnn_proj)
            hooks.watch_output("text_proj", model.text_proj)
            # `fused` == input to model.fc (concat or attn-residual).
            hooks.watch_input("fused", model.fc)
            # Per-FC outputs: each fc block is (Linear, Activation, [Dropout]).
            fc_blocks = _split_sequential_blocks(model.fc)
            for i, block in enumerate(fc_blocks):
                hooks.watch_output(f"fc_{i}", block[-1])  # output of activation/dropout
            # `penultimate` == input to output_layer.
            hooks.watch_input("penultimate", model.output_layer)

            with torch.no_grad():
                _ = model(mpnn_t, text_t)

            if fc_layer_index is not None:
                key = f"fc_{fc_layer_index}"
                if key not in hooks.captured:
                    raise ValueError(
                        f"fc_layer_index {fc_layer_index} out of range "
                        f"(model has {len(fc_blocks)} FC blocks)"
                    )
                return hooks.captured[key].cpu().numpy()
            if layer not in hooks.captured:
                raise ValueError(
                    f"Layer '{layer}' not available for fusion model. "
                    f"Captured: {sorted(hooks.captured)}"
                )
            return hooks.captured[layer].cpu().numpy()

    def _predict_embedding(
        self, smiles: List[str], *,
        layer: str, fc_layer_index: Optional[int], batch_size: int,
    ) -> Tuple[List[str], npt.NDArray[np.float32]]:
        """Extract activations from an embedding-FFN model.

        ``readout`` returns the MPNN
        embedding directly; other layers walk the FFN's ``layers``
        Sequential, split at each :class:`nn.Linear` boundary.

        Args:
            smiles: SMILES strings to encode.
            layer: Layer name requested by the caller.
            fc_layer_index: Optional explicit FC layer index (overrides
                ``layer``).
            batch_size: Inference batch size (unused — kept for API
                symmetry with the other dispatch branches).

        Returns:
            ``(parsed_smiles, embeddings)`` averaged across FFN ensemble
            members.
        """
        if layer in ("readout", "mpnn_readout"):
            parsed, X = self._mpnn_rep.predict(smiles)
            return list(parsed), X.astype(np.float32)

        parsed, X = self._mpnn_rep.predict(smiles)

        if not len(parsed):
            dim = self.get_layer_info().get(layer, self._fc_hidden_size)
            return [], np.empty((0, dim), dtype=np.float32)

        X_t = torch.FloatTensor(X).to(self._device)
        per_model: List[np.ndarray] = []
        for m in self._ffn_models:
            per_model.append(
                self._run_embedding_hooked(m, X_t, layer, fc_layer_index)
            )
        emb = np.mean(per_model, axis=0).astype(np.float32)
        return list(parsed), emb

    def _run_embedding_hooked(
        self, model: nn.Module, x: torch.Tensor,
        layer: str, fc_layer_index: Optional[int],
    ) -> np.ndarray:
        """Forward an EmbeddingFFN with hooks; return the requested activation."""
        with _HookCollector() as hooks:
            # NeuralNetwork.layers is a Sequential of
            # [Linear, (BN), Activation, (Dropout)] blocks + a final Linear.
            # Group back into blocks so we can hook the tail of each.
            blocks = _split_sequential_blocks(model.layers)
            for i, block in enumerate(blocks):
                hooks.watch_output(f"fc_{i}", block[-1])
            hooks.watch_input("penultimate", model.output_layer)

            with torch.no_grad():
                _ = model(x)

            if fc_layer_index is not None:
                key = f"fc_{fc_layer_index}"
                if key not in hooks.captured:
                    raise ValueError(
                        f"fc_layer_index {fc_layer_index} out of range "
                        f"(model has {len(blocks)} FC blocks)"
                    )
                return hooks.captured[key].cpu().numpy()
            if layer not in hooks.captured:
                raise ValueError(
                    f"Layer '{layer}' not available for embedding model. "
                    f"Captured: {sorted(hooks.captured)}"
                )
            return hooks.captured[layer].cpu().numpy()

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _validate_layer(self, layer: str, fc_layer_index: Optional[int]) -> None:
        """Raise if the requested layer is not available for this model type.

        Args:
            layer: Layer name to validate against
                :meth:`get_layer_info`.
            fc_layer_index: When provided, validation is skipped here and
                deferred to the per-architecture predict path.

        Raises:
            ValueError: If ``layer`` is not a key in
                :meth:`get_layer_info` (and ``fc_layer_index`` is ``None``).
        """
        if fc_layer_index is not None:
            return  # index is validated by each predict path
        if layer not in self.get_layer_info():
            raise ValueError(
                f"Layer '{layer}' not available for model_type "
                f"'{self.model_type}'. Valid: {self.available_layers}"
            )


# ----------------------------------------------------------------------
# Module-level helpers
# ----------------------------------------------------------------------


def _load_ensemble(
    model_dir: str,
    make_model: Callable[[], nn.Module],
    load_fn: Callable[[str, nn.Module], nn.Module],
    *,
    ensemble: bool,
    n_folds: int,
) -> List[nn.Module]:
    """Load ensemble or single model safetensors from a directory."""
    models: List[nn.Module] = []
    if ensemble:
        for i in range(n_folds):
            path = os.path.join(model_dir, f"model_{i}.safetensors")
            if not os.path.exists(path):
                break
            m = make_model()
            m = load_fn(path, m)
            m.eval()
            models.append(m)
    else:
        path = os.path.join(model_dir, "model.safetensors")
        if not os.path.exists(path):
            path = os.path.join(model_dir, "model_0.safetensors")
        m = make_model()
        m = load_fn(path, m)
        m.eval()
        models.append(m)
    return models


def _split_sequential_blocks(seq: nn.Sequential) -> List[List[nn.Module]]:
    """Split a Sequential into blocks, each starting at a Linear layer.

    For a stack like ``[Linear, BN, Activation, Dropout, Linear, BN,
    Activation, Dropout, Linear]`` this yields three blocks whose last
    elements are the tensors the caller typically wants to hook.
    """
    blocks: List[List[nn.Module]] = []
    current: List[nn.Module] = []
    for mod in seq:
        if isinstance(mod, nn.Linear) and current:
            blocks.append(current)
            current = []
        current.append(mod)
    if current:
        blocks.append(current)
    return blocks


def extract_representation(
    model_dir: str,
    smiles: Union[str, List[str]],
    *,
    layer: str = "readout",
    fc_layer_index: Optional[int] = None,
    xyz: Optional[Union[str, List[str]]] = None,
    batch_size: int = 64,
    device: Optional[str] = None,
    model_type: Optional[str] = None,
    mpnn_dir: Optional[str] = None,
    distill_model_dir: Optional[str] = None,
) -> Tuple[List[str], npt.NDArray[np.float32]]:
    """One-shot convenience wrapper around :class:`UnifiedRepresentation`."""
    rep = UnifiedRepresentation(
        model_dir,
        device=device,
        model_type=model_type,
        mpnn_dir=mpnn_dir,
        distill_model_dir=distill_model_dir,
    )
    return rep.predict(
        smiles, xyz=xyz,
        layer=layer, fc_layer_index=fc_layer_index, batch_size=batch_size,
    )
