"""Small policy/value network and CPU/MPS training primitives."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any, Sequence

import numpy as np

try:
    import torch
    from torch import nn
    from torch.nn import functional as F
except ImportError as exc:  # pragma: no cover - environment-dependent message
    raise ImportError(
        "AlphaZero model support requires the isolated training environment; "
        "install training/alphazero/requirements.txt"
    ) from exc

from .encoding import EncodedState


POLICY_SIZE = 2026


class PolicyValueNet(nn.Module):
    """A compact board/market encoder with policy, outcome, and margin heads."""

    def __init__(
        self,
        *,
        market_slots: int,
        scalar_count: int,
        market_feature_count: int,
        action_count: int = POLICY_SIZE,
        embedding_dim: int = 8,
        board_dim: int = 96,
        hidden_dim: int = 256,
        seed: int = 0,
    ):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.market_slots = market_slots
            self.scalar_count = scalar_count
            self.market_feature_count = market_feature_count
            self.action_count = action_count
            self.embedding_dim = embedding_dim
            self.board_fc1 = nn.Linear(2 * 81, board_dim)
            self.board_fc2 = nn.Linear(board_dim, board_dim)
            self.market_embedding = nn.Embedding(market_slots + 1, embedding_dim, padding_idx=0)
            concat_size = (
                board_dim
                + market_slots * embedding_dim
                + market_slots * market_feature_count
                + scalar_count
            )
            self.trunk_fc1 = nn.Linear(concat_size, hidden_dim)
            self.trunk_fc2 = nn.Linear(hidden_dim, hidden_dim // 2)
            trunk_size = hidden_dim // 2
            self.policy_head = nn.Linear(trunk_size, action_count)
            self.value_head = nn.Linear(trunk_size, 1)
            self.margin_head = nn.Linear(trunk_size, 1)

    def forward(
        self,
        boards: torch.Tensor,
        scalars: torch.Tensor,
        market_ids: torch.Tensor,
        market_features: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        board = boards.float().flatten(start_dim=1)
        board = F.relu(self.board_fc1(board))
        board = F.relu(self.board_fc2(board))
        market = self.market_embedding(market_ids.long()).flatten(start_dim=1)
        patch_context = market_features.float().flatten(start_dim=1)
        shared = torch.cat((board, market, patch_context, scalars.float()), dim=1)
        shared = F.relu(self.trunk_fc1(shared))
        shared = F.relu(self.trunk_fc2(shared))
        return self.policy_head(shared), torch.tanh(self.value_head(shared)).squeeze(-1), \
            torch.tanh(self.margin_head(shared)).squeeze(-1)


def tensors_from_encoded(
    states: Sequence[EncodedState], device: str | torch.device = "cpu"
) -> tuple[torch.Tensor, ...]:
    if not states:
        raise ValueError("cannot build a tensor batch from no states")
    boards = np.stack([item.boards for item in states])
    scalars = np.stack([item.scalars for item in states])
    market_ids = np.stack([item.market_ids for item in states])
    market_features = np.stack([item.market_features for item in states])
    legal = np.stack([item.action_mask for item in states])
    return (
        torch.as_tensor(boards, device=device),
        torch.as_tensor(scalars, device=device),
        torch.as_tensor(market_ids, device=device),
        torch.as_tensor(market_features, device=device),
        torch.as_tensor(legal, device=device),
    )


def masked_policy(logits: torch.Tensor, legal_mask: torch.Tensor) -> torch.Tensor:
    if logits.shape != legal_mask.shape:
        raise ValueError("policy logits and legal-action mask must have matching shapes")
    if not bool(legal_mask.any(dim=-1).all()):
        raise ValueError("each encoded state must have at least one legal action")
    safe_logits = logits.masked_fill(~legal_mask.bool(), torch.finfo(logits.dtype).min)
    return torch.softmax(safe_logits, dim=-1)


def alpha_zero_loss(
    logits: torch.Tensor,
    value: torch.Tensor,
    margin: torch.Tensor,
    legal_mask: torch.Tensor,
    target_policy: torch.Tensor,
    target_value: torch.Tensor,
    target_margin: torch.Tensor | None = None,
    *,
    margin_weight: float = 0.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Masked policy cross-entropy plus actor-relative terminal-value MSE."""

    if target_policy.shape != logits.shape:
        raise ValueError("policy target must be dense and match policy-logit shape")
    target_policy = target_policy * legal_mask.to(target_policy.dtype)
    target_mass = target_policy.sum(dim=-1, keepdim=True)
    if bool((target_mass <= 0).any()):
        raise ValueError("policy targets must assign positive mass to a legal action")
    target_policy = target_policy / target_mass
    safe_logits = logits.masked_fill(~legal_mask.bool(), torch.finfo(logits.dtype).min)
    policy_loss = -(target_policy * F.log_softmax(safe_logits, dim=-1)).sum(dim=-1).mean()
    value_loss = F.mse_loss(value, target_value.float())
    if target_margin is None or margin_weight == 0:
        margin_loss = torch.zeros((), dtype=logits.dtype, device=logits.device)
    else:
        margin_loss = F.mse_loss(margin, target_margin.float())
    total = policy_loss + value_loss + margin_weight * margin_loss
    return total, {
        "loss": float(total.detach().cpu()),
        "policy_loss": float(policy_loss.detach().cpu()),
        "value_loss": float(value_loss.detach().cpu()),
        "margin_loss": float(margin_loss.detach().cpu()),
    }


def policy_value(
    model: PolicyValueNet,
    state: EncodedState,
    *,
    device: str | torch.device = "cpu",
) -> tuple[np.ndarray, float, float]:
    """Return a legal normalized prior and scalar outcomes for one position."""

    model.eval()
    with torch.inference_mode():
        board, scalars, market, features, mask = tensors_from_encoded([state], device)
        logits, value, margin = model(board, scalars, market, features)
        prior = masked_policy(logits, mask)
    if str(device).startswith("mps"):
        torch.mps.synchronize()
    result = prior[0].detach().cpu().numpy().astype(np.float32)
    if not np.isfinite(result).all() or abs(float(result.sum()) - 1.0) > 1e-5:
        raise ValueError("model produced a non-finite or unnormalized legal prior")
    if np.any(result[~state.action_mask] != 0.0):
        raise ValueError("model assigned nonzero prior to an illegal action")
    return result, float(value.item()), float(margin.item())


def save_checkpoint(
    path: str | Path,
    model: PolicyValueNet,
    optimizer: torch.optim.Optimizer | None,
    metadata: dict[str, Any],
) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{destination.name}.", suffix=".tmp",
                                     dir=destination.parent)
    os.close(fd)
    try:
        torch.save(
            {
                "state_dict": model.state_dict(),
                "optimizer": optimizer.state_dict() if optimizer is not None else None,
                "metadata": metadata,
            },
            temporary,
        )
        with open(temporary, "rb") as stream:
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def load_checkpoint(
    path: str | Path,
    model: PolicyValueNet,
    optimizer: torch.optim.Optimizer | None = None,
) -> dict[str, Any]:
    if str(path).endswith(".mlx.zip"):
        from .mlx_model import read_mlx_weights

        arrays, metadata = read_mlx_weights(path)
        state = model.state_dict()
        for key, value in arrays.items():
            if key not in state:
                raise ValueError(f"MLX checkpoint has an unknown model parameter: {key}")
            state[key] = torch.as_tensor(value, dtype=state[key].dtype)
        model.load_state_dict(state, strict=True)
        return metadata
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    if optimizer is not None and checkpoint.get("optimizer") is not None:
        optimizer.load_state_dict(checkpoint["optimizer"])
    return dict(checkpoint.get("metadata", {}))
