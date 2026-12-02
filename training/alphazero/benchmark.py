"""Reproducible CPU/MPS/MLX benchmarks on frozen Patchwork positions."""

from __future__ import annotations

import argparse
import copy
import gzip
import hashlib
import json
import os
import platform
import statistics
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

from patchwork.game import PatchworkGame

from .config import SearchConfig
from .encoding import EncodedState, encode_game, restore_game
from .fast_geometry import legal_actions as fast_legal_actions
from .manifest import write_json_atomic
from .puct import PUCTSearch
from .selfplay import TorchEvaluator, make_model_config
from .torch_model import PolicyValueNet, masked_policy, tensors_from_encoded


def _percentile(values: list[float], fraction: float) -> float:
    return float(np.percentile(np.asarray(values, dtype=np.float64), fraction * 100))


def _measure(fn: Callable[[], Any], *, warmup: int, repeats: int) -> list[float]:
    for _ in range(warmup):
        fn()
    samples = []
    for _ in range(repeats):
        started = time.perf_counter()
        fn()
        samples.append(time.perf_counter() - started)
    return samples


def build_profile_states(seeds: tuple[int, ...] = (12038, 12039)) -> dict[str, EncodedState]:
    """Take early, middle, special, late, and near-terminal states from old seeds."""

    captured: dict[str, EncodedState] = {}
    for seed in seeds:
        game = PatchworkGame()
        game.reset(seed=seed, shuffle_patches=True)
        rng = np.random.default_rng(seed ^ 0xB34C)
        while not game._require_state().terminated:
            state = game._require_state()
            legal = game.legal_actions()
            if not captured:
                captured["opening"] = encode_game(game, actions=legal)
            times = [player.time for player in state.players]
            if (
                "middle" not in captured
                and 16 <= max(times) <= 35
                and state.phase.value == "normal"
                and len(legal) > 1
            ):
                captured["middle"] = encode_game(game, actions=legal)
            if "special" not in captured and state.phase.value == "special_placement":
                captured["special"] = encode_game(game, actions=legal)
            if (
                "late" not in captured
                and 38 <= max(times) < 49
                and state.phase.value == "normal"
                and len(legal) > 1
            ):
                captured["late"] = encode_game(game, actions=legal)
            if "near_terminal" not in captured and max(times) >= 49:
                captured["near_terminal"] = encode_game(game, actions=legal)
            purchases = legal[1:] if state.phase.value == "normal" else []
            action = int(rng.choice(purchases if purchases and rng.random() < 0.75 else legal))
            game.step(action)
            if game._require_state().terminated:
                break
    missing = {"opening", "middle", "special", "late", "near_terminal"} - captured.keys()
    if missing:
        raise RuntimeError(f"profile corpus did not produce required phases: {sorted(missing)}")
    return captured


def save_profile_corpus(path: str | Path, states: dict[str, EncodedState]) -> str:
    """Persist the frozen profiling fixtures atomically and return their hash."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 1,
        "purpose": "search substrate profiling only; never model/strength selection",
        "positions": {name: state.to_payload() for name, state in sorted(states.items())},
    }
    encoded = json.dumps(payload, separators=(",", ":"), allow_nan=False).encode("utf-8")
    fd, temporary = tempfile.mkstemp(prefix=f".{destination.name}.", suffix=".tmp",
                                     dir=destination.parent)
    try:
        with os.fdopen(fd, "wb") as raw:
            with gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as stream:
                stream.write(encoded)
            raw.flush()
            os.fsync(raw.fileno())
        os.replace(temporary, destination)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise
    return hashlib.sha256(destination.read_bytes()).hexdigest()


def _torch_batch(states: list[EncodedState], device: str):
    boards, scalars, market, features, legal = tensors_from_encoded(states, device=device)
    target = np.zeros((len(states), 2026), dtype=np.float32)
    for index, state in enumerate(states):
        action = int(np.flatnonzero(state.action_mask)[0])
        target[index, action] = 1.0
    import torch

    return boards, scalars, market, features, legal, torch.as_tensor(target, device=device), \
        torch.zeros((len(states),), dtype=torch.float32, device=device)


def _torch_inference_benchmark(model, states: dict[str, EncodedState], device: str) -> dict[str, Any]:
    import torch

    if device == "mps":
        if not torch.backends.mps.is_available():
            return {"available": False, "reason": "PyTorch MPS is unavailable"}
        model = copy.deepcopy(model).to("mps").eval()
    else:
        model = model.cpu().eval()
    samples = list(states.values())
    rows: dict[str, Any] = {"available": True, "batch_sizes": {}}

    def sync() -> None:
        if device == "mps":
            torch.mps.synchronize()

    for batch_size in (1, 8, 32, 128):
        batch_states = [samples[index % len(samples)] for index in range(batch_size)]

        def end_to_end():
            inputs = tensors_from_encoded(batch_states, device=device)
            with torch.inference_mode():
                logits, value, margin = model(*inputs[:4])
                result = masked_policy(logits, inputs[4])
            sync()
            return result, value, margin

        times = _measure(end_to_end, warmup=4, repeats=24)
        inputs = tensors_from_encoded(batch_states, device=device)

        def forward_only():
            with torch.inference_mode():
                logits, value, margin = model(*inputs[:4])
                result = masked_policy(logits, inputs[4])
            sync()
            return result, value, margin

        forward = _measure(forward_only, warmup=4, repeats=24)
        rows["batch_sizes"][str(batch_size)] = {
            "end_to_end_ms": {
                "p50": _percentile(times, 0.5) * 1000,
                "p95": _percentile(times, 0.95) * 1000,
                "examples_per_second": batch_size / statistics.mean(times),
            },
            "forward_only_ms": {
                "p50": _percentile(forward, 0.5) * 1000,
                "p95": _percentile(forward, 0.95) * 1000,
                "examples_per_second": batch_size / statistics.mean(forward),
            },
        }
    return rows


def _torch_training_benchmark(model, states: dict[str, EncodedState], device: str) -> dict[str, Any]:
    import torch
    from .torch_model import alpha_zero_loss

    if device == "mps" and not torch.backends.mps.is_available():
        return {"available": False, "reason": "PyTorch MPS is unavailable"}
    samples = list(states.values())
    output: dict[str, Any] = {"available": True, "batch_sizes": {}}

    def sync() -> None:
        if device == "mps":
            torch.mps.synchronize()

    for batch_size in (64, 128, 256):
        working = copy.deepcopy(model).to(device).train()
        optimizer = torch.optim.AdamW(working.parameters(), lr=1e-3, weight_decay=1e-4)
        batch_states = [samples[index % len(samples)] for index in range(batch_size)]
        batch = _torch_batch(batch_states, device)

        def train_step():
            boards, scalars, market, features, legal, target, target_value = batch
            optimizer.zero_grad(set_to_none=True)
            logits, value, margin = working(boards, scalars, market, features)
            loss, _ = alpha_zero_loss(
                logits, value, margin, legal, target, target_value,
                margin_weight=0.0,
            )
            loss.backward()
            optimizer.step()
            sync()
            return float(loss.detach().cpu())

        times = _measure(train_step, warmup=2, repeats=7)
        output["batch_sizes"][str(batch_size)] = {
            "step_ms_p50": _percentile(times, 0.5) * 1000,
            "step_ms_p95": _percentile(times, 0.95) * 1000,
            "examples_per_second": batch_size / statistics.mean(times),
            "last_loss": train_step(),
        }
    return output


def benchmark_mlx(states: dict[str, EncodedState], torch_model, *, training: bool) -> dict[str, Any]:
    import mlx.core as mx
    import mlx.optimizers as optim
    import torch

    if not mx.metal.is_available():
        return {"available": False, "reason": "MLX Metal device is unavailable"}
    from .mlx_model import (
        MLXPolicyValueNet,
        arrays_from_encoded,
        copy_torch_weights,
        masked_prior,
        mlx_train_step,
    )

    mx.set_default_device(mx.gpu)
    samples = list(states.values())
    model_config = make_model_config()
    model = MLXPolicyValueNet(**{key: model_config[key] for key in (
        "market_slots", "scalar_count", "market_feature_count", "action_count",
        "embedding_dim", "board_dim", "hidden_dim",
    )})
    copy_torch_weights(model, torch_model.state_dict())
    output: dict[str, Any] = {
        "available": True,
        "device": "MLX default GPU",
        "batch_sizes": {},
    }
    for batch_size in (1, 8, 32, 128):
        batch_states = [samples[index % len(samples)] for index in range(batch_size)]

        def inference():
            arrays = arrays_from_encoded(batch_states)
            logits, value, margin = model(*arrays[:4])
            prior = masked_prior(logits, arrays[4])
            mx.eval(prior, value, margin)
            return prior, value

        times = _measure(inference, warmup=4, repeats=24)
        arrays = arrays_from_encoded(batch_states)

        def forward_only():
            logits, value, margin = model(*arrays[:4])
            prior = masked_prior(logits, arrays[4])
            mx.eval(prior, value, margin)
            return prior, value

        forward = _measure(forward_only, warmup=4, repeats=24)
        output["batch_sizes"][str(batch_size)] = {
            "end_to_end_ms": {
                "p50": _percentile(times, 0.5) * 1000,
                "p95": _percentile(times, 0.95) * 1000,
                "examples_per_second": batch_size / statistics.mean(times),
            },
            "forward_only_ms": {
                "p50": _percentile(forward, 0.5) * 1000,
                "p95": _percentile(forward, 0.95) * 1000,
                "examples_per_second": batch_size / statistics.mean(forward),
            },
        }

    if training:
        for batch_size in (64, 128, 256):
            batch_states = [samples[index % len(samples)] for index in range(batch_size)]
            arrays = arrays_from_encoded(batch_states)
            targets = np.zeros((batch_size, 2026), dtype=np.float32)
            for index, item in enumerate(batch_states):
                targets[index, int(np.flatnonzero(item.action_mask)[0])] = 1.0
            batch = (*arrays[:5], mx.array(targets), mx.zeros((batch_size,)))
            working = MLXPolicyValueNet(**{key: model_config[key] for key in (
                "market_slots", "scalar_count", "market_feature_count", "action_count",
                "embedding_dim", "board_dim", "hidden_dim",
            )})
            copy_torch_weights(working, torch_model.state_dict())
            optimizer = optim.AdamW(learning_rate=1e-3, weight_decay=1e-4)

            def train_step():
                return mlx_train_step(working, batch, optimizer=optimizer)

            times = _measure(train_step, warmup=2, repeats=7)
            output["batch_sizes"][f"train_{batch_size}"] = {
                "step_ms_p50": _percentile(times, 0.5) * 1000,
                "step_ms_p95": _percentile(times, 0.95) * 1000,
                "examples_per_second": batch_size / statistics.mean(times),
                "last_loss": train_step(),
            }
    return output


def run_backend_benchmarks(
    *, run_training: bool = True, profile_output: str | Path | None = None
) -> dict[str, Any]:
    import torch

    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    fixtures = build_profile_states()
    profile_sha = save_profile_corpus(profile_output, fixtures) if profile_output else None
    model_config = make_model_config(seed=11)
    model = PolicyValueNet(**model_config).cpu().eval()
    with torch.inference_mode():
        first = tensors_from_encoded([fixtures["opening"]])
        base_logits, base_value, _ = model(*first[:4])
        base_prior = masked_policy(base_logits, first[4])[0].numpy()

    torch_cpu = _torch_inference_benchmark(model, fixtures, "cpu")
    torch_mps = _torch_inference_benchmark(model, fixtures, "mps")
    torch_train_cpu = _torch_training_benchmark(model, fixtures, "cpu") if run_training else {}
    torch_train_mps = _torch_training_benchmark(model, fixtures, "mps") if run_training else {}
    mlx_rows = benchmark_mlx(fixtures, model, training=run_training)
    parity: dict[str, Any] = {"tolerance": 5e-4, "cpu_vs_mps": None, "cpu_vs_mlx": None}
    if torch_mps.get("available"):
        inputs = tensors_from_encoded([fixtures["opening"]], device="mps")
        mps_model = copy.deepcopy(model).to("mps").eval()
        with torch.inference_mode():
            logits, value, _ = mps_model(*inputs[:4])
            prior = masked_policy(logits, inputs[4])
        torch.mps.synchronize()
        parity["cpu_vs_mps"] = {
            "max_prior_abs_diff": float(np.max(np.abs(base_prior - prior[0].cpu().numpy()))),
            "value_abs_diff": float(abs(float(base_value.item()) - float(value.item()))),
        }
    if mlx_rows.get("available"):
        import mlx.core as mx
        from .mlx_model import MLXPolicyValueNet, arrays_from_encoded, copy_torch_weights, masked_prior

        mx.set_default_device(mx.gpu)
        mlx_model = MLXPolicyValueNet(**{key: model_config[key] for key in (
            "market_slots", "scalar_count", "market_feature_count", "action_count",
            "embedding_dim", "board_dim", "hidden_dim",
        )})
        copy_torch_weights(mlx_model, model.state_dict())
        arrays = arrays_from_encoded([fixtures["opening"]])
        logits, value, _ = mlx_model(*arrays[:4])
        prior = masked_prior(logits, arrays[4])
        mx.eval(prior, value)
        parity["cpu_vs_mlx"] = {
            "max_prior_abs_diff": float(np.max(np.abs(base_prior - np.asarray(prior[0])))),
            "value_abs_diff": float(abs(float(base_value.item()) - float(value.item()))),
        }

    evaluator = TorchEvaluator(model, "cpu")
    puct: dict[str, Any] = {}
    engine_profile: dict[str, Any] = {}
    for name, encoded in fixtures.items():
        game = restore_game(encoded.to_payload())
        actions = game.legal_actions()
        fast_actions = fast_legal_actions(game)
        if actions != fast_actions:
            raise AssertionError(f"fast legality mismatch in {name} profile fixture")
        clone_times = _measure(game.clone, warmup=5, repeats=50)
        encode_times = _measure(lambda: encode_game(game, actions=actions), warmup=3, repeats=30)
        slow_step_times = _measure(
            lambda: game.clone().step(actions[0]), warmup=3, repeats=20
        )
        known_step_times = _measure(
            lambda: game.clone().step_known_legal(actions[0]), warmup=3, repeats=20
        )
        legal_times = _measure(game.legal_actions, warmup=3, repeats=30)
        fast_legal_times = _measure(lambda: fast_legal_actions(game), warmup=3, repeats=30)
        fixed_search: dict[str, Any] = {}
        result = None
        elapsed = 0.0
        for simulations in (16, 32, 64, 128):
            def run_search():
                return PUCTSearch(
                    evaluator,
                    SearchConfig(simulations=simulations, dirichlet_fraction=0.0),
                    seed=12038,
                ).search(game)

            started = time.perf_counter()
            cold_result = run_search()
            cold_elapsed = time.perf_counter() - started
            repeated = _measure(run_search, warmup=1, repeats=5)
            result = run_search()
            elapsed = statistics.median(repeated)
            fixed_search[str(simulations)] = {
                "completed_simulations": result.completed_simulations,
                "cold_first_decision_ms": cold_elapsed * 1000,
                "warm_ms_p50": _percentile(repeated, 0.5) * 1000,
                "warm_ms_p95": _percentile(repeated, 0.95) * 1000,
                "warm_simulations_per_second": result.completed_simulations / max(elapsed, 1e-9),
                "selected_action_legal": result.selected_action in actions,
                "cold_selected_action_legal": cold_result.selected_action in actions,
            }
        puct[name] = {
            "legal_actions": result.legal_action_count,
            "simulations": result.completed_simulations,
            "simulations_per_second": result.completed_simulations / max(elapsed, 1e-9),
            "decision_ms": elapsed * 1000,
            "selected_action_legal": bool(game._require_state() and result.selected_action in game.legal_actions()),
            "merged_equivalent_actions": result.merged_equivalent_actions,
        }
        engine_profile[name] = {
            "legal_action_count": len(actions),
            "turn_count": game._require_state().turn_count,
            "player_times": [player.time for player in game._require_state().players],
            "phase": game._require_state().phase.value,
            "source_parity": actions == fast_actions,
            "legal_actions_ms_p50": _percentile(legal_times, 0.5) * 1000,
            "fast_legal_actions_ms_p50": _percentile(fast_legal_times, 0.5) * 1000,
            "clone_ms_p50": _percentile(clone_times, 0.5) * 1000,
            "clone_plus_checked_step_ms_p50": _percentile(slow_step_times, 0.5) * 1000,
            "clone_plus_known_legal_step_ms_p50": _percentile(known_step_times, 0.5) * 1000,
            "lossless_encoding_ms_p50": _percentile(encode_times, 0.5) * 1000,
            "fixed_simulation_search": fixed_search,
        }
    result = {
        "protocol": "patchwork-alphazero-v1",
        "benchmark_seed_stratum": "old_profile_only; not training, tuning, or strength evidence",
        "seeds": [12038, 12039],
        "python": platform.python_version(),
        "platform": platform.platform(),
        "hardware": {
            "machine": "MacBook Pro M4 Pro",
            "cpu_cores": 14,
            "performance_cores": 10,
            "efficiency_cores": 4,
            "gpu_cores": 20,
            "unified_memory_gb": 48,
        },
        "thread_limits": {"torch_intra_op": 1, "torch_inter_op": 1, "openmp": 1},
        "model": model_config,
        "profile_corpus": {
            "path": str(profile_output) if profile_output else None,
            "sha256": profile_sha,
            "position_types": sorted(fixtures),
        },
        "numerical_parity": parity,
        "inference": {"torch_cpu": torch_cpu, "torch_mps": torch_mps, "mlx_gpu": mlx_rows},
        "training": {"torch_cpu": torch_train_cpu, "torch_mps": torch_train_mps},
        "puct_cpu": puct,
        "engine_and_search_profile": engine_profile,
    }
    for key, parity_row in result["numerical_parity"].items():
        if key == "tolerance" or parity_row is None:
            continue
        if parity_row["max_prior_abs_diff"] > result["numerical_parity"]["tolerance"]:
            raise AssertionError(f"{key} prior differs beyond declared tolerance")
        if parity_row["value_abs_diff"] > result["numerical_parity"]["tolerance"]:
            raise AssertionError(f"{key} value differs beyond declared tolerance")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("experiments/alphazero/protocol-20260924/backend-benchmark.json"))
    parser.add_argument("--skip-training", action="store_true")
    args = parser.parse_args()
    profile_path = args.output.with_name(f"{args.output.stem}-positions.json.gz")
    result = run_backend_benchmarks(
        run_training=not args.skip_training,
        profile_output=profile_path,
    )
    write_json_atomic(args.output, result)
    print(json.dumps({
        "output": str(args.output),
        "cpu_batch1_p50_ms": result["inference"]["torch_cpu"]["batch_sizes"]["1"]["end_to_end_ms"]["p50"],
        "mps_available": result["inference"]["torch_mps"]["available"],
        "mlx_available": result["inference"]["mlx_gpu"]["available"],
        "puct_opening_sims_per_second": result["puct_cpu"]["opening"]["simulations_per_second"],
    }, sort_keys=True))


if __name__ == "__main__":
    main()
