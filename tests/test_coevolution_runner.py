import scripts.train_genetic as runner


def _genome_with_cost(cost):
    baseline = runner.Genome.seed_baseline()
    return runner.Genome(cost, *baseline.as_vector()[1:])


def test_peer_schedule_has_unique_edges_and_fixed_degree():
    pairs = runner._peer_pairs(8, 2, runner.np.random.default_rng(7))
    assert len(pairs) == 8
    assert len(set(pairs)) == 8
    degrees = {index: 0 for index in range(8)}
    for left, right in pairs:
        degrees[left] += 1
        degrees[right] += 1
    assert set(degrees.values()) == {2}


def test_per_game_margin_is_clipped_before_averaging_and_seats_are_reported():
    records = [
        {
            "outcome": "win",
            "score_difference": 100,
            "candidate_seat": 0,
            "decision_ms": {"candidate": [1.0], "opponent": [1.0]},
            "illegal_actions": {"candidate": 0, "opponent": 0},
        },
        {
            "outcome": "loss",
            "score_difference": -100,
            "candidate_seat": 1,
            "decision_ms": {"candidate": [2.0], "opponent": [2.0]},
            "illegal_actions": {"candidate": 0, "opponent": 0},
        },
    ]
    summary = runner._summarize_records(records)
    assert summary["points"] == 0.5
    assert summary["mean_clipped_margin"] == 0.5
    assert summary["seats"]["seat_0"]["games"] == 1
    assert summary["seats"]["seat_1"]["games"] == 1


def test_engine_winner_controls_tied_game_outcome():
    record = runner._play_match_game(
        runner.Genome.seed_baseline(),
        runner.Genome.seed_baseline(),
        market_seed=0,
        patch_order="standard",
        candidate_seat=0,
        candidate_id="a",
        opponent_id="b",
        opponent_kind="genetic",
        opponent_stream_id=0,
        task_id="tie-check",
    )
    assert record["termination_reason"] == "completed"
    assert record["engine_winner"] in (0, 1, None)
    if record["scores"][0] == record["scores"][1]:
        assert record["outcome"] == ("draw" if record["engine_winner"] is None else "win" if record["engine_winner"] == 0 else "loss")


def test_promotion_jobs_use_small_responsive_seed_batches():
    genome = runner.Genome.seed_baseline()
    candidates = [runner.Individual("candidate", genome)]
    references = [runner.ReferenceSlot("baseline", "genetic", genome, 12)]
    jobs = runner._promotion_jobs(
        candidates,
        references,
        tuple(range(10_000, 10_005)),
        seed_batch_size=2,
    )

    assert [job["seeds"] for job in jobs] == [[10_000, 10_001], [10_002, 10_003], [10_004]]
    assert len({job["task_id"] for job in jobs}) == len(jobs)
    assert all(len(job["seeds"]) <= 2 for job in jobs)
    assert sum(len(job["seeds"]) * 2 for job in jobs) == 10


def test_candidate_pool_prioritizes_final_and_recent_champions_then_archive():
    champions = [runner.Individual(f"g{index}", _genome_with_cost(1.0 + index / 10)) for index in range(6)]
    archive = [runner.Individual("specialist-a", _genome_with_cost(2.0))]
    population = [runner.Individual("population-a", _genome_with_cost(2.1))]

    candidates = runner._candidate_pool(
        population,
        archive,
        champions,
        runner.Genome.seed_baseline(),
        limit=6,
    )

    assert [candidate.parents[0] for candidate in candidates[:4]] == ["g5", "g4", "g3", "g2"]
    assert candidates[4].parents == ("specialist-a",)
    assert candidates[5].parents == ("population-a",)


def test_evaluation_task_ids_change_when_genomes_change():
    baseline = runner.Genome.seed_baseline()
    changed = _genome_with_cost(1.1)
    references = [runner.ReferenceSlot("baseline", "genetic", baseline, 12)]
    original = [runner.Individual("candidate", baseline)]
    revised = [runner.Individual("candidate", changed)]

    original_validation = runner._validation_jobs(original, references, (8_000,))
    revised_validation = runner._validation_jobs(revised, references, (8_000,))
    original_promotion = runner._promotion_jobs(original, references, (10_000,))
    revised_promotion = runner._promotion_jobs(revised, references, (10_000,))

    assert original_validation[0]["task_id"] != revised_validation[0]["task_id"]
    assert original_promotion[0]["task_id"] != revised_promotion[0]["task_id"]
