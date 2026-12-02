"""Versioned run settings and non-overlapping market-seed partitions."""

from __future__ import annotations

from dataclasses import asdict, dataclass


SEED_PARTITIONS = {
    "training": (30000, 40000),
    "development": (40000, 42000),
    "promotion": (50000, 51000),
}


@dataclass(frozen=True)
class HardwareBudget:
    """Conservative starting limits for the 14-core, 48-GB M4 Pro."""

    actor_processes_to_benchmark: tuple[int, ...] = (4, 6, 8)
    blas_threads_per_actor: int = 1
    max_actor_count: int = 8
    working_set_target_gb: float = 32.0
    working_set_investigation_gb: float = 36.0
    replay_cache_gb: float = 2.0
    job_wall_hours: float = 6.0
    inference_batches: tuple[int, ...] = (1, 8, 32, 128)
    training_batches: tuple[int, ...] = (64, 128, 256)

    def validate(self) -> None:
        if self.actor_processes_to_benchmark != (4, 6, 8):
            raise ValueError("the initial actor sweep is fixed at 4, 6, and 8")
        if self.blas_threads_per_actor != 1:
            raise ValueError("use one BLAS/OpenMP thread per actor")
        if not 0 < self.working_set_target_gb < self.working_set_investigation_gb < 48:
            raise ValueError("working-set limits must leave room in unified memory")
        if not 0 < self.job_wall_hours <= 6:
            raise ValueError("each local job must be capped at six hours")


@dataclass(frozen=True)
class SearchConfig:
    simulations: int = 64
    c_puct: float = 1.5
    widening_scale: float = 2.0
    widening_exponent: float = 0.5
    dirichlet_alpha: float = 0.3
    dirichlet_fraction: float = 0.25
    temperature_moves: int = 12
    temperature: float = 1.0
    max_move_seconds: float | None = None

    def validate(self) -> None:
        if self.simulations <= 0 or self.c_puct < 0:
            raise ValueError("simulations must be positive and c_puct non-negative")
        if self.widening_scale <= 0 or not 0 < self.widening_exponent <= 1:
            raise ValueError("progressive-widening parameters are invalid")
        if self.dirichlet_alpha <= 0 or not 0 <= self.dirichlet_fraction <= 1:
            raise ValueError("root exploration parameters are invalid")
        if self.max_move_seconds is not None and self.max_move_seconds <= 0:
            raise ValueError("max_move_seconds must be positive when supplied")


def seed_partition(seed: int) -> str:
    """Return the frozen split for a seed or reject unregistered seeds."""

    for name, (start, stop) in SEED_PARTITIONS.items():
        if start <= seed < stop:
            return name
    raise ValueError(f"seed {seed} is outside the registered AlphaZero ranges")


def partition_payload() -> dict[str, object]:
    return {
        name: {"start_inclusive": bounds[0], "stop_exclusive": bounds[1]}
        for name, bounds in SEED_PARTITIONS.items()
    }
