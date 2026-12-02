"""MLX mirror of the compact Torch model used for backend comparisons."""

from __future__ import annotations

import io
import json
import os
import tempfile
import zipfile
from pathlib import Path
from typing import Any, Sequence

import numpy as np

try:
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
except ImportError as exc:  # pragma: no cover - environment-dependent message
    raise ImportError(
        "MLX is available only in the isolated native Apple-silicon environment"
    ) from exc

from .encoding import EncodedState


class MLXPolicyValueNet(nn.Module):
    def __init__(
        self,
        *,
        market_slots: int,
        scalar_count: int,
        market_feature_count: int,
        action_count: int = 2026,
        embedding_dim: int = 8,
        board_dim: int = 96,
        hidden_dim: int = 256,
    ):
        super().__init__()
        self.market_slots = market_slots
        self.market_feature_count = market_feature_count
        self.board_fc1 = nn.Linear(2 * 81, board_dim)
        self.board_fc2 = nn.Linear(board_dim, board_dim)
        self.market_embedding = nn.Embedding(market_slots + 1, embedding_dim)
        concat_size = (
            board_dim
            + market_slots * embedding_dim
            + market_slots * market_feature_count
            + scalar_count
        )
        self.trunk_fc1 = nn.Linear(concat_size, hidden_dim)
        self.trunk_fc2 = nn.Linear(hidden_dim, hidden_dim // 2)
        self.policy_head = nn.Linear(hidden_dim // 2, action_count)
        self.value_head = nn.Linear(hidden_dim // 2, 1)
        self.margin_head = nn.Linear(hidden_dim // 2, 1)

    def __call__(self, boards, scalars, market_ids, market_features):
        board = boards.astype(mx.float32).reshape((boards.shape[0], -1))
        board = mx.maximum(self.board_fc1(board), 0.0)
        board = mx.maximum(self.board_fc2(board), 0.0)
        market = self.market_embedding(market_ids.astype(mx.int32))
        market = market.reshape((market.shape[0], -1))
        patch_context = market_features.astype(mx.float32).reshape(
            (market_features.shape[0], -1)
        )
        shared = mx.concatenate((board, market, patch_context, scalars.astype(mx.float32)), axis=1)
        shared = mx.maximum(self.trunk_fc1(shared), 0.0)
        shared = mx.maximum(self.trunk_fc2(shared), 0.0)
        return (
            self.policy_head(shared),
            mx.tanh(self.value_head(shared)).squeeze(-1),
            mx.tanh(self.margin_head(shared)).squeeze(-1),
        )


def copy_torch_weights(model: MLXPolicyValueNet, torch_state: dict[str, object]) -> None:
    """Load a Torch state dict without changing the shared model definition."""

    for layer_name in (
        "board_fc1",
        "board_fc2",
        "market_embedding",
        "trunk_fc1",
        "trunk_fc2",
        "policy_head",
        "value_head",
        "margin_head",
    ):
        layer = getattr(model, layer_name)
        for parameter in ("weight", "bias"):
            key = f"{layer_name}.{parameter}"
            if key not in torch_state:
                continue
            array = torch_state[key].detach().cpu().numpy().copy()
            setattr(layer, parameter, mx.array(array))
    mx.eval(model.parameters())


def arrays_from_encoded(states: Sequence[EncodedState]):
    if not states:
        raise ValueError("cannot build an MLX batch from no states")
    return (
        mx.array(np.stack([item.boards for item in states])),
        mx.array(np.stack([item.scalars for item in states])),
        mx.array(np.stack([item.market_ids for item in states]).astype(np.int32)),
        mx.array(np.stack([item.market_features for item in states])),
        mx.array(np.stack([item.action_mask for item in states])),
    )


def masked_prior(logits, legal_mask):
    safe = mx.where(legal_mask, logits, -1.0e9)
    prior = mx.softmax(safe, axis=-1)
    prior = mx.where(legal_mask, prior, 0.0)
    return prior / mx.maximum(mx.sum(prior, axis=-1, keepdims=True), 1.0e-30)


def mlx_train_step(
    model: MLXPolicyValueNet,
    batch,
    optimizer=None,
    *,
    margin_weight: float = 0.0,
) -> float:
    """Run one synchronized optimizer step for the training-throughput sweep."""

    if optimizer is None:
        optimizer = optim.Adam(learning_rate=1.0e-3)
    if len(batch) not in (7, 8):
        raise ValueError("MLX training batch must contain policy/value and optional margin targets")
    boards, scalars, market_ids, market_features, legal, target_policy, target_value = batch[:7]
    target_margin = batch[7] if len(batch) == 8 else None

    def loss_fn(current_model):
        logits, value, margin = current_model(boards, scalars, market_ids, market_features)
        safe = mx.where(legal, logits, -1.0e9)
        log_probs = safe - mx.logsumexp(safe, axis=-1, keepdims=True)
        target = target_policy * legal.astype(mx.float32)
        target = target / mx.maximum(mx.sum(target, axis=-1, keepdims=True), 1.0e-30)
        policy_loss = -mx.sum(target * log_probs, axis=-1).mean()
        value_loss = mx.square(value - target_value).mean()
        if target_margin is not None and margin_weight:
            margin_loss = mx.square(margin - target_margin).mean()
        else:
            margin_loss = mx.array(0.0, dtype=mx.float32)
        return policy_loss + value_loss + margin_weight * margin_loss

    loss_and_grad = nn.value_and_grad(model, loss_fn)
    loss, gradients = loss_and_grad(model)
    optimizer.update(model, gradients)
    mx.eval(loss, model.parameters(), optimizer.state)
    return float(loss.item())


def _pack_tree(value: Any, arrays: dict[str, np.ndarray], path: str) -> dict[str, Any]:
    if isinstance(value, dict):
        return {
            "kind": "dict",
            "items": {str(key): _pack_tree(child, arrays, f"{path}.{key}")
                      for key, child in value.items()},
        }
    if isinstance(value, (list, tuple)):
        return {
            "kind": "tuple" if isinstance(value, tuple) else "list",
            "items": [_pack_tree(child, arrays, f"{path}.{index}")
                      for index, child in enumerate(value)],
        }
    if hasattr(value, "shape") and hasattr(value, "dtype"):
        key = f"arr_{len(arrays):06d}"
        arrays[key] = np.asarray(value)
        return {"kind": "array", "key": key}
    if value is None or isinstance(value, (bool, int, float, str)):
        return {"kind": "scalar", "value": value}
    raise TypeError(f"unsupported MLX checkpoint value at {path}: {type(value)!r}")


def _unpack_tree(tree: dict[str, Any], arrays: dict[str, np.ndarray]):
    kind = tree["kind"]
    if kind == "dict":
        return {key: _unpack_tree(child, arrays) for key, child in tree["items"].items()}
    if kind == "list":
        return [_unpack_tree(child, arrays) for child in tree["items"]]
    if kind == "tuple":
        return tuple(_unpack_tree(child, arrays) for child in tree["items"])
    if kind == "array":
        return mx.array(arrays[tree["key"]])
    if kind == "scalar":
        return tree["value"]
    raise ValueError(f"invalid MLX checkpoint tree node: {kind}")


def _model_arrays(model: MLXPolicyValueNet) -> dict[str, np.ndarray]:
    mx.eval(model.parameters())
    result = {}
    for layer_name in (
        "board_fc1", "board_fc2", "market_embedding", "trunk_fc1", "trunk_fc2",
        "policy_head", "value_head", "margin_head",
    ):
        layer = getattr(model, layer_name)
        for parameter in ("weight", "bias"):
            if hasattr(layer, parameter):
                result[f"model.{layer_name}.{parameter}"] = np.asarray(
                    getattr(layer, parameter)
                )
    return result


def save_mlx_checkpoint(
    path: str | Path,
    model: MLXPolicyValueNet,
    optimizer,
    metadata: dict[str, Any],
) -> None:
    """Store model and AdamW state together in one atomic resumable archive."""

    arrays = _model_arrays(model)
    state_tree = _pack_tree(optimizer.state, arrays, "optimizer") if optimizer is not None else None
    npz = io.BytesIO()
    np.savez_compressed(npz, **arrays)
    archive_metadata = {"metadata": metadata, "optimizer_state": state_tree}
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{destination.name}.", suffix=".tmp",
                                     dir=destination.parent)
    try:
        with os.fdopen(fd, "wb") as raw:
            with zipfile.ZipFile(raw, "w", compression=zipfile.ZIP_DEFLATED) as archive:
                archive.writestr(
                    "metadata.json",
                    json.dumps(archive_metadata, sort_keys=True, allow_nan=False),
                )
                archive.writestr("arrays.npz", npz.getvalue())
            raw.flush()
            os.fsync(raw.fileno())
        os.replace(temporary, destination)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def load_mlx_checkpoint(
    path: str | Path,
    model: MLXPolicyValueNet,
    optimizer=None,
) -> dict[str, Any]:
    with zipfile.ZipFile(path, "r") as archive:
        metadata = json.loads(archive.read("metadata.json"))
        with np.load(io.BytesIO(archive.read("arrays.npz")), allow_pickle=False) as stored:
            arrays = {key: stored[key] for key in stored.files}
    for layer_name in (
        "board_fc1", "board_fc2", "market_embedding", "trunk_fc1", "trunk_fc2",
        "policy_head", "value_head", "margin_head",
    ):
        layer = getattr(model, layer_name)
        for parameter in ("weight", "bias"):
            key = f"model.{layer_name}.{parameter}"
            if key in arrays:
                setattr(layer, parameter, mx.array(arrays[key]))
    if optimizer is not None and metadata.get("optimizer_state") is not None:
        restored = _unpack_tree(metadata["optimizer_state"], arrays)
        state = optimizer.state
        state.clear()
        state.update(restored)
    mx.eval(model.parameters(), optimizer.state if optimizer is not None else model.parameters())
    return dict(metadata.get("metadata", {}))


def read_mlx_weights(path: str | Path) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Read arrays for cross-backend evaluation and inference."""

    with zipfile.ZipFile(path, "r") as archive:
        metadata = json.loads(archive.read("metadata.json")).get("metadata", {})
        with np.load(io.BytesIO(archive.read("arrays.npz")), allow_pickle=False) as stored:
            arrays = {
                key.removeprefix("model."): stored[key]
                for key in stored.files
                if key.startswith("model.")
            }
    return arrays, metadata
