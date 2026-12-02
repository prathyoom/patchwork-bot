import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from patchwork.web.api import create_app


def test_api_create_and_action_round_trip():
    client = TestClient(create_app())
    created = client.post("/api/games", json={"humanPlayer": 0, "seed": 3}).json()
    assert created["gameId"]
    response = client.post(
        f"/api/games/{created['gameId']}/actions", json={"type": "advance"}
    )
    assert response.status_code == 200
    assert response.json()["events"]


def test_api_accepts_genetic_opponent_selection():
    client = TestClient(create_app())
    response = client.post(
        "/api/games",
        json={"humanPlayer": 0, "opponent": "genetic", "seed": 3},
    )
    assert response.status_code == 200
    assert response.json()["opponent"] == "genetic"


def test_api_accepts_mcts_opponent_selection():
    client = TestClient(create_app())
    response = client.post(
        "/api/games",
        json={"humanPlayer": 0, "opponent": "mcts", "seed": 3},
    )
    assert response.status_code == 200
    assert response.json()["opponent"] == "mcts"


def test_api_accepts_geometry_mcts_opponent_selection():
    client = TestClient(create_app())
    response = client.post(
        "/api/games",
        json={"humanPlayer": 0, "opponent": "geometry_mcts", "seed": 3},
    )
    assert response.status_code == 200
    assert response.json()["opponent"] == "geometry_mcts"


def test_api_rejects_illegal_move_without_traceback():
    client = TestClient(create_app())
    created = client.post("/api/games", json={"humanPlayer": 0, "seed": 3}).json()
    response = client.post(
        f"/api/games/{created['gameId']}/actions",
        json={
            "type": "buy_patch",
            "marketOffset": 0,
            "orientation": 0,
            "x": 8,
            "y": 8,
        },
    )
    assert response.status_code == 409
    assert response.json()["error"]["code"] == "ILLEGAL_ACTION"
