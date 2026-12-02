"""Resumable masked policy/value training from disk-backed replay."""

from __future__ import annotations

import hashlib
import os
import platform
import resource
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

from .config import HardwareBudget
from .encoding import encode_game, restore_game
from .manifest import (
    create_immutable_manifest,
    experiment_manifest,
    source_fingerprints,
    write_json_atomic,
)
from .replay import BoundedReplayCache, ReplayStore
from .selfplay import make_model_config


def _training_examples(
    replay_root: Path, cache_bytes: int, seed: int, geometry_teacher_repeats: int = 3
) -> tuple[BoundedReplayCache, BoundedReplayCache]:
    store = ReplayStore(replay_root)
    train_cache = BoundedReplayCache(cache_bytes, seed=seed)
    validation_cache = BoundedReplayCache(max(cache_bytes // 4, 1), seed=seed + 1)
    train_games = 0
    validation_games = 0
    for record in store.iter_games():
        if record.get("seed_partition") != "training":
            raise ValueError(f"replay game {record.get('game_id')} is outside training partition")
        # Hold out complete market seeds (including every game/model version
        # recorded on that market) so nearby positions cannot leak across sets.
        target = validation_cache if int(record["seed"]) % 10 == 0 else train_cache
        repeats = (
            geometry_teacher_repeats
            if target is train_cache
            and record.get("model_version") == "geometry-state-value-mcts-v1"
            else 1
        )
        target.add_completed_games([record] * repeats)
        if target is validation_cache:
            validation_games += 1
        else:
            train_games += 1
    if len(train_cache) == 0 or len(validation_cache) == 0:
        raise ValueError(f"no training positions found in {replay_root}")
    train_cache.games_loaded = train_games
    validation_cache.games_loaded = validation_games
    return train_cache, validation_cache


def _build_batch_from_examples(examples: list[dict[str, Any]]):
    import torch

    from .torch_model import tensors_from_encoded

    batch_size = len(examples)
    if batch_size <= 0:
        raise ValueError("cannot build a batch from no replay examples")
    states = []
    policy = np.zeros((batch_size, 2026), dtype=np.float32)
    values = np.zeros((batch_size,), dtype=np.float32)
    margins = np.zeros((batch_size,), dtype=np.float32)
    for row, example in enumerate(examples):
        payload = example["state"]
        game = restore_game(payload)
        legal = [int(action) for action in payload["legal_actions"]]
        encoded = encode_game(game, actions=legal)
        policy_target = _policy_target_for_example(example)
        for action, probability in policy_target:
            action = int(action)
            probability = float(probability)
            if action < 0 or action >= policy.shape[1] or not encoded.action_mask[action]:
                raise ValueError("replay policy assigns mass to an illegal action")
            if not np.isfinite(probability) or probability < 0:
                raise ValueError("replay policy contains an invalid probability")
            policy[row, action] += probability
        if policy[row].sum() <= 0:
            raise ValueError("replay policy target has zero legal mass")
        values[row] = float(example["value"])
        margins[row] = float(example.get("score_margin", 0.0))
        states.append(encoded)
    boards, scalars, market, features, legal = tensors_from_encoded(states)
    return (
        boards,
        scalars,
        market,
        features,
        legal,
        torch.as_tensor(policy, dtype=torch.float32),
        torch.as_tensor(values, dtype=torch.float32),
        torch.as_tensor(margins, dtype=torch.float32),
        states,
    )


def _build_batch(cache: BoundedReplayCache, batch_size: int):
    return _build_batch_from_examples(cache.sample(batch_size))


def _policy_target_for_example(example: dict[str, Any]) -> list[list[float | int]]:
    if (
        example.get("exploratory_legal_action")
        and "policy_target_source" not in example
    ):
        # Older replays stored the random transition as the policy target.
        # Recover the actual teacher action saved alongside it.
        teacher_action = int(example.get("teacher_action", example["chosen_action"]))
        return [[teacher_action, 1.0]]
    return example["policy"]


def _source_files(root: Path) -> list[Path]:
    paths = [
        root / "ALPHAZERO_EXECUTION_PLAN.md",
        root / "src/patchwork/actions.py",
        root / "src/patchwork/catalog.py",
        root / "src/patchwork/game.py",
        root / "src/patchwork/rules.py",
        root / "src/patchwork/state.py",
        root / "src/patchwork/agents/genetic_agent.py",
        root / "src/patchwork/agents/mcts_agent.py",
    ]
    paths.extend(sorted((root / "training/alphazero").glob("*.py")))
    paths.extend(path for path in (
        root / "scripts/run_alphazero_selfplay.py",
        root / "scripts/train_alphazero.py",
    ) if path.exists())
    return paths


def _save_training_checkpoint(
    path: Path,
    backend: str,
    model,
    optimizer,
    metadata: dict[str, Any],
) -> None:
    if backend == "mlx":
        from .mlx_model import save_mlx_checkpoint

        save_mlx_checkpoint(path, model, optimizer, metadata)
    else:
        from .torch_model import save_checkpoint

        save_checkpoint(path, model, optimizer, metadata)


def train(
    *,
    replay_root: str | Path,
    run_dir: str | Path,
    backend: str = "cpu",
    batch_size: int = 128,
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-4,
    margin_weight: float = 0.0,
    max_hours: float = 2.0,
    max_steps: int | None = None,
    checkpoint_every: int = 250,
    cache_gb: float = 2.0,
    seed: int = 20260924,
    resume: str | Path | None = None,
) -> dict[str, Any]:
    """Train under a hard wall-clock cap, saving complete resumable checkpoints."""

    budget = HardwareBudget()
    budget.validate()
    if backend not in {"cpu", "mps", "mlx"}:
        raise ValueError("backend must be cpu, mps, or mlx")
    if backend == "mps" and not 0 < batch_size <= 256:
        raise ValueError("MPS batch size must be in the measured 1-256 range")
    if max_hours <= 0 or max_hours > 6:
        raise ValueError("every local training job is capped at six hours")
    if batch_size not in (64, 128, 256):
        raise ValueError("training batch size must be one of the profiled 64/128/256 values")
    if max_steps is not None and max_steps <= 0:
        raise ValueError("max_steps must be positive")
    if checkpoint_every <= 0 or cache_gb <= 0:
        raise ValueError("checkpoint interval and cache size must be positive")

    job_started = time.perf_counter()
    hard_deadline = job_started + max_hours * 3600.0
    import torch
    from .torch_model import PolicyValueNet, alpha_zero_loss, load_checkpoint

    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    replay_path = Path(replay_root).resolve()
    output = Path(run_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    cancel_file = output / "CANCEL"
    cancel_file.unlink(missing_ok=True)
    run_config = {
        "backend": backend,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "weight_decay": weight_decay,
        "margin_weight": margin_weight,
        "max_hours": max_hours,
        "max_steps": max_steps,
        "checkpoint_every": checkpoint_every,
        "replay_root": str(replay_path),
        "replay_cache_gb": cache_gb,
        "validation_split": "complete market seeds where seed % 10 == 0",
        "validation_sample_cap": 512,
        "geometry_teacher_replay_repeats": 3,
        "seed": seed,
        "resume_from": str(Path(resume).resolve()) if resume else None,
    }
    root = Path(__file__).resolve().parents[2]
    manifest = experiment_manifest(
        name=output.name,
        config=run_config,
        fingerprints=source_fingerprints(_source_files(root), root),
        python_version=platform.python_version(),
        platform_string=platform.platform(),
        hardware={
            "machine": "MacBook Pro M4 Pro",
            "cpu_cores": 14,
            "performance_cores": 10,
            "efficiency_cores": 4,
            "gpu_cores": 20,
            "unified_memory_gb": 48,
        },
    )
    create_immutable_manifest(output / "manifest.json", manifest)
    replay_cache, validation_cache = _training_examples(
        replay_path, int(cache_gb * 1024**3), seed,
        geometry_teacher_repeats=3,
    )
    example = replay_cache.sample(1)[0]
    example_game = restore_game(example["state"])
    dimensions = make_model_config(seed=seed)
    if len(example_game.patches) + 1 != dimensions["market_slots"]:
        raise ValueError("replay catalogue is incompatible with the current model schema")

    model = PolicyValueNet(**dimensions).cpu()
    train_device = "mps" if backend == "mps" else "cpu"
    if backend != "mlx":
        model = model.to(train_device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    start_step = 0
    optimizer_restored = False
    checkpoint_path = Path(resume).resolve() if resume else None
    metadata: dict[str, Any] = {}
    if checkpoint_path:
        metadata = load_checkpoint(checkpoint_path, model, optimizer if backend != "mlx" else None)
        start_step = int(metadata.get("step", 0))
        optimizer_restored = backend != "mlx" and not str(checkpoint_path).endswith(".mlx.zip")

    if backend == "mlx":
        import mlx.core as mx
        import mlx.optimizers as mlx_optim
        from .mlx_model import (
            MLXPolicyValueNet,
            arrays_from_encoded,
            copy_torch_weights,
            load_mlx_checkpoint,
            mlx_train_step,
        )

        if not mx.metal.is_available():
            raise RuntimeError("MLX Metal is unavailable; run outside the sandbox")
        mx.set_default_device(mx.gpu)
        model_config = {key: dimensions[key] for key in (
            "market_slots", "scalar_count", "market_feature_count", "action_count",
            "embedding_dim", "board_dim", "hidden_dim",
        )}
        mlx_model = MLXPolicyValueNet(**model_config)
        copy_torch_weights(mlx_model, model.state_dict())
        mlx_optimizer = mlx_optim.AdamW(
            learning_rate=learning_rate,
            weight_decay=weight_decay,
        )
        if checkpoint_path and str(checkpoint_path).endswith(".mlx.zip"):
            load_mlx_checkpoint(checkpoint_path, mlx_model, mlx_optimizer)
            optimizer_restored = True

    start = job_started
    deadline = hard_deadline
    updates = start_step
    positions_seen = 0
    losses: list[float] = []
    checkpoint_versions: list[str] = []
    validation_history: list[dict[str, float | int]] = []
    validation_batch = _build_batch(
        validation_cache, min(512, len(validation_cache))
    )
    validation_tensors = validation_batch[:8]
    validation_states = validation_batch[8]
    stop_reason = "max_steps" if max_steps is not None else "hard_wall_clock_limit"
    status_path = output / "status.json"
    latest_name = "latest.mlx.zip" if backend == "mlx" else "latest.pt"
    latest_validation: dict[str, float | int] | None = None

    def measure_validation(step: int) -> dict[str, float | int]:
        nonlocal latest_validation
        target_policy = validation_tensors[5]
        target_value = validation_tensors[6]
        if backend == "mlx":
            from .mlx_model import arrays_from_encoded

            arrays = arrays_from_encoded(validation_states)
            legal, mx_policy, mx_value = (
                arrays[4], mx.array(target_policy.numpy()), mx.array(target_value.numpy())
            )
            logits, value, _ = mlx_model(
                arrays[0], arrays[1], arrays[2], arrays[3]
            )
            safe = mx.where(legal, logits, -1.0e9)
            log_probs = safe - mx.logsumexp(safe, axis=-1, keepdims=True)
            mx_policy = mx_policy * legal.astype(mx.float32)
            mx_policy = mx_policy / mx.maximum(
                mx.sum(mx_policy, axis=-1, keepdims=True), 1.0e-30
            )
            policy_ce = -mx.sum(mx_policy * log_probs, axis=-1).mean()
            value_mse = mx.square(value - mx_value).mean()
            value_mae = mx.abs(value - mx_value).mean()
            value_sign = mx.mean((value >= 0.0) == (mx_value >= 0.0))
            policy_top1 = mx.mean(
                mx.argmax(safe, axis=-1) == mx.argmax(mx_policy, axis=-1)
            )
            mx.eval(policy_ce, value_mse, value_mae, value_sign, policy_top1)
            metrics = {
                "policy_cross_entropy": float(policy_ce.item()),
                "value_mse": float(value_mse.item()),
                "value_mae": float(value_mae.item()),
                "value_sign_accuracy": float(value_sign.item()),
                "policy_top1_accuracy": float(policy_top1.item()),
            }
        else:
            model.eval()
            with torch.inference_mode():
                tensors = tuple(tensor.to(train_device) for tensor in validation_tensors)
                logits, value, _ = model(*tensors[:4])
                safe = logits.masked_fill(
                    ~tensors[4].bool(), torch.finfo(logits.dtype).min
                )
                normalized_target = tensors[5] * tensors[4].to(tensors[5].dtype)
                normalized_target = normalized_target / normalized_target.sum(
                    dim=-1, keepdim=True
                )
                log_probs = torch.log_softmax(safe, dim=-1)
                metrics = {
                    "policy_cross_entropy": float(
                        -(normalized_target * log_probs).sum(dim=-1).mean().item()
                    ),
                    "value_mse": float(
                        torch.square(value - tensors[6]).mean().item()
                    ),
                    "value_mae": float(
                        torch.abs(value - tensors[6]).mean().item()
                    ),
                    "value_sign_accuracy": float(
                        ((value >= 0) == (tensors[6] >= 0)).float().mean().item()
                    ),
                    "policy_top1_accuracy": float(
                        (safe.argmax(dim=-1) == normalized_target.argmax(dim=-1))
                        .float().mean().item()
                    ),
                }
            model.train()
        latest_validation = {"step": step, **metrics}
        validation_history.append(latest_validation)
        write_json_atomic(output / "validation.json", {"records": validation_history})
        return latest_validation

    def save(step: int, loss: float | None) -> str:
        path = output / latest_name
        metadata = {
            "model_version": f"{backend}-step-{step:08d}",
            "model_config": dimensions,
            "backend": backend,
            "step": step,
            "last_loss": loss,
            "replay_cache_examples": len(replay_cache),
            "replay_cache_bytes": replay_cache.bytes_used,
            "sampler_seed": seed,
            "optimizer_state_restored_on_resume": optimizer_restored,
            "validation": latest_validation,
            "protocol": "patchwork-alphazero-v1",
        }
        snapshot = output / f"step-{step:08d}{'.mlx.zip' if backend == 'mlx' else '.pt'}"
        if not snapshot.exists():
            _save_training_checkpoint(snapshot, backend, mlx_model if backend == "mlx" else model,
                                      mlx_optimizer if backend == "mlx" else optimizer, metadata)
        fd, temporary = tempfile.mkstemp(prefix=f".{latest_name}.", suffix=".tmp", dir=output)
        os.close(fd)
        try:
            shutil.copyfile(snapshot, temporary)
            with open(temporary, "rb") as stream:
                os.fsync(stream.fileno())
            os.replace(temporary, path)
        except BaseException:
            try:
                os.unlink(temporary)
            except FileNotFoundError:
                pass
            raise
        return hashlib.sha256(path.read_bytes()).hexdigest()

    try:
        while max_steps is None or updates - start_step < max_steps:
            if time.perf_counter() >= deadline:
                stop_reason = "hard_wall_clock_limit"
                break
            if cancel_file.exists():
                stop_reason = "cancel_file"
                break
            batch = _build_batch(replay_cache, batch_size)
            states = batch[8]
            tensors = batch[:8]
            positions_seen += batch_size
            if backend == "mlx":
                mlx_arrays = arrays_from_encoded(states)
                policy_target = tensors[5].numpy()
                value_target = tensors[6].numpy()
                margin_target = tensors[7].numpy()
                mlx_batch = (*mlx_arrays, mx.array(policy_target), mx.array(value_target),
                             mx.array(margin_target))
                loss = mlx_train_step(
                    mlx_model, mlx_batch, mlx_optimizer, margin_weight=margin_weight
                )
            else:
                batch = tuple(tensor.to(train_device) for tensor in tensors)
                logits, value, margin = model(*batch[:4])
                total, metrics = alpha_zero_loss(
                    logits, value, margin, batch[4], batch[5], batch[6], batch[7],
                    margin_weight=margin_weight,
                )
                optimizer.zero_grad(set_to_none=True)
                total.backward()
                optimizer.step()
                if train_device == "mps":
                    torch.mps.synchronize()
                loss = metrics["loss"]
            losses.append(loss)
            updates += 1
            elapsed = time.perf_counter() - start
            if updates % checkpoint_every == 0:
                measure_validation(updates)
                checkpoint_versions.append(save(updates, loss))
            if updates == start_step + 1 or updates % 10 == 0:
                last_loss = float(np.mean(losses[-20:])) if losses else None
                rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)
                eta = (
                    max(0.0, (max_steps - (updates - start_step)) * elapsed / max(1, updates - start_step))
                    if max_steps is not None else max(0.0, deadline - time.perf_counter())
                )
                write_json_atomic(status_path, {
                    "phase": "training",
                    "updates": updates,
                    "updates_this_job": updates - start_step,
                    "percent": (
                        100.0 * min(1.0, (updates - start_step) / max_steps)
                        if max_steps is not None else 100.0 * min(1.0, elapsed / (max_hours * 3600.0))
                    ),
                    "positions_seen": positions_seen,
                    "positions_per_hour": positions_seen / max(elapsed, 1e-9) * 3600,
                    "elapsed_seconds": elapsed,
                    "eta_seconds": eta,
                    "loss": last_loss,
                    "backend": backend,
                    "batch_size": batch_size,
                    "model_version": f"{backend}-step-{updates:08d}",
                    "replay_games_loaded": replay_cache.games_loaded,
                    "replay_positions_cached": len(replay_cache),
                    "validation_positions": len(validation_states),
                    "validation": latest_validation,
                    "replay_cache_bytes": replay_cache.bytes_used,
                    "process_peak_rss_mb": rss,
                    "optimizer_state_restored": optimizer_restored,
                    "stop_reason": "running",
                })
        if updates > start_step and updates % checkpoint_every != 0:
            measure_validation(updates)
            checkpoint_versions.append(save(updates, float(np.mean(losses[-20:])) if losses else None))
    except KeyboardInterrupt:
        stop_reason = "keyboard_interrupt"
        if updates > start_step:
            if not validation_history or validation_history[-1]["step"] != updates:
                measure_validation(updates)
            checkpoint_versions.append(save(updates, float(np.mean(losses[-20:])) if losses else None))
    finally:
        cancel_file.unlink(missing_ok=True)

    elapsed = time.perf_counter() - start
    last_loss = float(np.mean(losses[-20:])) if losses else None
    result = {
        "phase": "completed" if stop_reason in {"max_steps", "hard_wall_clock_limit"} else "interrupted",
        "backend": backend,
        "updates": updates,
        "updates_this_job": updates - start_step,
        "positions_seen": positions_seen,
        "positions_per_hour": positions_seen / max(elapsed, 1e-9) * 3600,
        "elapsed_seconds": elapsed,
        "last_loss": last_loss,
        "replay_games_loaded": replay_cache.games_loaded,
        "replay_positions_cached": len(replay_cache),
        "validation_games_loaded": validation_cache.games_loaded,
        "validation_positions_cached": len(validation_cache),
        "validation_positions_evaluated": len(validation_states),
        "validation_history": validation_history,
        "replay_cache_bytes": replay_cache.bytes_used,
        "optimizer_state_restored": optimizer_restored,
        "checkpoint_sha256": checkpoint_versions[-1] if checkpoint_versions else None,
        "stop_reason": stop_reason,
    }
    write_json_atomic(status_path, result)
    write_json_atomic(output / "final.json", result)
    return result
