from patchwork.web.sessions import SessionStore


def test_session_applies_human_action_and_returns_events():
    session = SessionStore().create(human_player=0, seed=2, shuffle=False)
    initial = session.start()
    assert initial["activePlayer"] == 0
    result = session.apply_human({"type": "advance"})
    assert result["events"]
    assert result["events"][0]["source"] == "human"
    assert result["turnCount"] >= 1


def test_player_one_session_runs_opening_ai_turn():
    session = SessionStore().create(human_player=1, seed=2, shuffle=False)
    result = session.start()
    assert result["events"]
    assert all(event["source"] == "ai" for event in result["events"])
    assert result["activePlayer"] == 1


def test_genetic_session_uses_the_tuned_agent_for_ai_turns():
    session = SessionStore().create(
        human_player=0,
        opponent="genetic",
        seed=2,
        shuffle=False,
    )
    initial = session.start()
    assert initial["opponent"] == "genetic"

    result = session.apply_human({"type": "advance"})
    assert result["events"]
    assert any(event["source"] == "ai" for event in result["events"])
    assert result["opponent"] == "genetic"


def test_mcts_session_uses_the_frozen_elite_configuration():
    session = SessionStore().create(
        human_player=0,
        opponent="mcts",
        seed=2,
        shuffle=False,
    )

    initial = session.start()

    assert initial["opponent"] == "mcts"
    assert session.agent.config.simulations == 96
    assert session.agent.config.rollout_policy == "quick"


def test_geometry_mcts_session_uses_the_state_value_artifact():
    session = SessionStore().create(
        human_player=1,
        opponent="geometry_mcts",
        seed=3,
        shuffle=True,
    )

    initial = session.start()

    assert initial["opponent"] == "geometry_mcts"
    assert session.agent.config.value_model == "state_value"
    assert session.agent.value_config.version == "state-value-v1"
    assert initial["events"]
    assert all(event["source"] == "ai" for event in initial["events"])
