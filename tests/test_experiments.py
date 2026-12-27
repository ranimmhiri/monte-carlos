"""Tests of the experiment runner."""

import csv
import random
from pathlib import Path

import pytest

import experiments
from experiments import (
    EXPLORATION,
    FINALS,
    GREEDY,
    RANDOM,
    SWEEPS,
    Matchup,
    ismcts,
    learned,
    legal_move_counts,
    omniscient,
    play_task,
    replay,
    run_matchups,
    wilson_interval,
)
from game import ChkobbaState


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


@pytest.mark.parametrize(
    "successes, n, low, high",
    [(50, 100, 0.4038, 0.5962), (0, 10, 0.0, 0.2775), (10, 10, 0.7225, 1.0)],
)
def test_wilson_interval(successes: int, n: int, low: float, high: float) -> None:
    assert wilson_interval(successes, n) == pytest.approx((low, high), abs=1e-4)


def test_wilson_interval_needs_data() -> None:
    with pytest.raises(ValueError):
        wilson_interval(0, 0)


@pytest.mark.parametrize("config", [RANDOM, GREEDY, omniscient(20), ismcts(20), learned(20)])
def test_row_contains_parameters_and_consistent_scores(config: experiments.AgentConfig) -> None:
    row = play_task((Matchup("test", config, GREEDY, 4), 3))
    assert (row["seed"], row["first_player"]) == ("test:3", 1)
    assert row["p0_agent"] == config.name
    assert row["p0_n_simulations"] == config.n_simulations
    assert row["p0_n_cards"] + row["p1_n_cards"] == 40
    assert row["p0_n_diamonds"] + row["p1_n_diamonds"] == 10
    assert row["p0_point_haya"] + row["p1_point_haya"] == 1
    for player in ("p0", "p1"):
        points = [value for name, value in row.items() if name.startswith(f"{player}_point_")]
        assert len(points) == 5
        assert sum(points) == row[f"{player}_score"]
    difference = row["p0_score"] - row["p1_score"]
    assert row["reward0"] == (0.5 if difference == 0 else float(difference > 0))


def test_config_builds_agent_with_its_parameters() -> None:
    agent = learned(70, 6).build()
    assert (agent.n_simulations, agent.c, agent.n_worlds, agent.rollout_moves) == (70, 1.41, 10, 6)


def test_run_writes_every_round_once_and_never_recomputes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(experiments, "N_WORKERS", 2)
    matchups = [Matchup("test", GREEDY, RANDOM, 6), Matchup("test", RANDOM, RANDOM, 6)]
    run_matchups("small", matchups, tmp_path)
    rows = read_csv(tmp_path / "small.csv")
    assert [row["seed"] for row in rows] == [f"test:{i}" for i in range(6)] * 2
    assert [row["first_player"] for row in rows] == ["0", "1"] * 6
    # Parallel processes do not change the results.
    expected = [play_task((m, i)) for m in matchups for i in range(6)]
    assert [row["reward0"] for row in rows] == [str(row["reward0"]) for row in expected]
    (tmp_path / "small.csv").write_text("intact", encoding="utf-8")
    run_matchups("small", matchups, tmp_path)
    assert (tmp_path / "small.csv").read_text(encoding="utf-8") == "intact"


def test_phases_use_separate_seeds() -> None:
    assert {m.phase for m in EXPLORATION} == {"explore"}
    assert {m.phase for sweep in SWEEPS.values() for m in sweep} == {"tuning"}
    assert {m.phase for final in FINALS.values() for m in final} == {"final"}


def test_replay_follows_the_same_round() -> None:
    rows = replay(EXPLORATION[2], 1)
    assert [row["move"] for row in rows] == list(range(1, 37))
    assert [row["player"] for row in rows] == [1, 0] * 18
    start = ChkobbaState.new(random.Random("explore:1:deal"), 1)
    assert rows[0]["n_legal_moves"] == len(start.legal_moves())
    result = play_task((EXPLORATION[2], 1))
    assert sum(r["chkobba"] for r in rows if r["player"] == 0) == result["p0_point_chkobbas"]
    counts = legal_move_counts(EXPLORATION[2], 1)
    assert [counts[f"move_{i}"] for i in range(1, 37)] == [r["n_legal_moves"] for r in rows]
