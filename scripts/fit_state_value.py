"""Fit a small regularized linear residual state-value artifact.

The target is final score minus the exact baseline.  Fitting uses paired
player differences so the resulting model is antisymmetric by construction.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from patchwork.agents.state_value import (  # noqa: E402
    FEATURE_NAMES,
    VALUE_MODEL_VERSION,
    exact_baseline,
    feature_vector,
)
from patchwork.game import PatchworkGame  # noqa: E402


def _records(path: Path) -> list[dict[str, object]]:
    with path.open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _rebuild(record: dict[str, object]) -> PatchworkGame:
    game = PatchworkGame()
    game.reset(seed=int(record["seed"]), shuffle_patches=True)
    for action in record["prefix"]:  # type: ignore[union-attr]
        game.step(int(action))
    return game


def fit(input_path: Path, output_path: Path, ridge: float = 1.0) -> dict[str, object]:
    records = _records(input_path)
    if not records:
        raise ValueError("input position file is empty")
    rows: list[tuple[int, np.ndarray, float]] = []
    for record in records:
        game = _rebuild(record)
        features = np.asarray(feature_vector(game, 0)) - np.asarray(feature_vector(game, 1))
        baseline_margin = exact_baseline(game, 0) - exact_baseline(game, 1)
        scores = record.get("final_scores")
        if not isinstance(scores, list) or len(scores) != 2:
            raise ValueError("each record must contain two final_scores")
        target = float(scores[0] - scores[1]) - baseline_margin
        rows.append((int(record["seed"]), features, target))
    train = [row for row in rows if row[0] % 5 != 0]
    test = [row for row in rows if row[0] % 5 == 0]
    if not test:
        test = train[-max(1, len(train) // 5):]
        train = train[:-len(test)]
    if not train:
        raise ValueError("need at least two seed partitions")
    x_train = np.vstack([row[1] for row in train])
    y_train = np.asarray([row[2] for row in train])
    # Standardizing the small feature matrix keeps the ridge solve stable when
    # one feature is a count (0..81) and another is a normalized ratio.
    means = x_train.mean(axis=0)
    scales = x_train.std(axis=0)
    scales = np.where(scales > 1e-8, scales, 1.0)
    x_standard = (x_train - means) / scales
    feature_count = x_standard.shape[1]
    gram = np.empty((feature_count, feature_count), dtype=float)
    for left in range(feature_count):
        for right in range(feature_count):
            gram[left, right] = float(np.sum(x_standard[:, left] * x_standard[:, right]))
    gram += ridge * np.eye(feature_count)
    target = np.asarray(
        [float(np.sum(x_standard[:, index] * y_train)) for index in range(feature_count)]
    )
    standardized_weights = np.linalg.solve(gram, target)
    weights = standardized_weights / scales
    x_test = np.vstack([row[1] for row in test])
    y_test = np.asarray([row[2] for row in test])
    predictions = x_test @ weights
    rmse = float(np.sqrt(np.mean((predictions - y_test) ** 2)))
    mae = float(np.mean(np.abs(predictions - y_test)))
    artifact = {
        "schema": 1,
        "version": VALUE_MODEL_VERSION,
        "feature_names": list(FEATURE_NAMES),
        "weights": [float(value) for value in weights],
        "feature_means": [float(value) for value in means],
        "feature_scales": [float(value) for value in scales],
        "temperature": 18.0,
        "residual_scale": 1.0,
        "ridge": ridge,
        "records": len(records),
        "train_records": len(train),
        "test_records": len(test),
        "test_residual_mae": mae,
        "test_residual_rmse": rmse,
        "seed_split": "seed modulo 5; modulo-zero held out",
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(artifact, indent=2, sort_keys=True) + "\n")
    return artifact


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ridge", type=float, default=1.0)
    args = parser.parse_args()
    if args.ridge <= 0:
        parser.error("--ridge must be positive")
    print(json.dumps(fit(args.input, args.output, args.ridge), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
