"""Tests for ModelArena multi-model evals, JSON schema, hallucination, retrieval, Elo, and regression."""

from fastapi.testclient import TestClient

from model_arena.main import create_app


def test_eval_suite_elo_and_regression() -> None:
    with TestClient(create_app()) as client:
        assert client.get("/api/v1/health").status_code == 200
        res = client.post(
            "/api/v1/evals/run",
            json={
                "models": ["arena-frontier-sim", "arena-balanced-sim", "arena-fast-sim"],
                "prompt_template": "Answer accurately: {prompt}",
                "baseline_prompt_template": "Answer fast: {prompt}",
            },
        )
        assert res.status_code == 200
        data = res.json()
        assert data["is_simulated"] is True
        assert data["models"][0]["pass_rate_pct"] >= data["models"][2]["pass_rate_pct"]
        assert data["regression"] is not None

        vote = client.post(
            "/api/v1/arena/vote",
            json={"model_a": "arena-frontier-sim", "model_b": "arena-fast-sim", "winner": "a"},
        )
        assert vote.status_code == 200
        lb = vote.json()["elo_leaderboard"]
        assert lb["arena-frontier-sim"] > lb["arena-fast-sim"]
