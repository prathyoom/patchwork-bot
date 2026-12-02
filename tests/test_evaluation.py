import numpy as np
import pytest

from evaluation.evaluate import evaluate, evaluate_benchmark_suite, evaluate_paired


class FirstLegalAgent:
    def select_action(self, action_mask):
        return int(np.flatnonzero(action_mask)[0])


class IllegalAgent:
    def select_action(self, _action_mask):
        return -1


def test_paired_evaluation_swaps_seats_and_splits_patch_orders():
    result = evaluate_paired(
        "first",
        "first",
        [7],
        patch_orders=("standard", "shuffled"),
        agent_factory=lambda _name, _seed: FirstLegalAgent(),
    )

    assert result["overall"]["games"] == 4
    assert result["by_patch_order"]["standard"]["games"] == 2
    assert result["by_patch_order"]["shuffled"]["games"] == 2
    assert result["by_agent_a_seat"]["player_0"]["games"] == 2
    assert result["by_agent_a_seat"]["player_1"]["games"] == 2
    assert result["overall"]["decisions"]["average_per_game"] > 0
    assert result["overall"]["decision_time"]["all"]["p95_ms"] is not None
    assert result["overall"]["illegal_actions"]["total"] == 0
    assert result["overall"]["win_rate_confidence_interval"]["method"] == "Wilson score"
    assert result["overall"]["score_difference_distribution"]["histogram"]


def test_illegal_action_is_counted_and_forfeited():
    result = evaluate_paired(
        "illegal",
        "first",
        [3],
        patch_orders=("standard",),
        agent_factory=lambda name, _seed: (
            IllegalAgent() if name == "illegal" else FirstLegalAgent()
        ),
    )

    assert result["overall"]["games"] == 2
    assert result["overall"]["losses"] == 2
    assert result["overall"]["illegal_actions"] == {
        "total": 2,
        "agent_a": 2,
        "agent_b": 0,
    }
    assert result["overall"]["incomplete_games"] == 2


def test_legacy_evaluate_requires_complete_pairs():
    with pytest.raises(ValueError, match="multiple of 2"):
        evaluate("random", "random", games=3, seed=0)


def test_benchmark_suite_exposes_unavailable_future_rungs():
    def factory(name, _seed):
        return IllegalAgent() if name == "candidate" else FirstLegalAgent()

    result = evaluate_benchmark_suite(
        "candidate",
        [1],
        patch_orders=("standard",),
        agent_factory=factory,
    )

    assert result["matchups"]["random_vs_random"]["status"] == "completed"
    assert result["matchups"]["candidate_vs_random"]["status"] == "completed"
    assert result["matchups"]["candidate_vs_search_champion"]["status"] == "unavailable"
    assert result["matchups"]["candidate_vs_rl_checkpoint_pool"]["status"] == "unavailable"
