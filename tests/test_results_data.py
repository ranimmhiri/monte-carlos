"""Tests of the numbers of the Results page, recomputed here with the csv module."""

import csv

import pytest

import results_data as results
from value import ValueFunction


def rewards(name: str, agent: str, opponent: str, n_simulations: str | None = None) -> list[str]:
    with open(results.RESULTS_DIR / f"{name}.csv", encoding="utf-8", newline="") as file:
        return [
            row["reward0"] for row in csv.DictReader(file)
            if (row["p0_agent"], row["p1_agent"]) == (agent, opponent)
            and n_simulations in (None, row["p0_n_simulations"])
        ]


def test_matchups_match_the_file() -> None:
    table = results.matchups("final")
    assert len(table) == 7
    for row in table.itertuples():
        expected = rewards("final", row.agent, row.opponent)
        assert row.rounds == len(expected) == 400
        assert (row.won, row.drawn, row.lost) == tuple(map(expected.count, ("1.0", "0.5", "0.0")))
        assert row.rate == pytest.approx(100 * row.won / 400)
        assert row.low < row.rate < row.high


def test_cost_is_the_gap_between_the_two_agents() -> None:
    gap, low, high = results.cost_of_hidden_cards()
    wins = [rewards("final", agent, "greedy").count("1.0") for agent in ("omniscient", "ismcts")]
    assert gap == pytest.approx((wins[0] - wins[1]) / 4)
    assert low < gap < high


def test_simulations_sweep() -> None:
    table = results.simulations_sweep()
    assert table.simulations.tolist() == ["50", "100", "250", "500", "1,000", "2,000"]
    for label, rate in zip(table.simulations, table.learned_rate):
        expected = rewards("sweep_simulations", "learned", "greedy", label.replace(",", ""))
        assert rate == pytest.approx(100 * expected.count("1.0") / len(expected))


def test_times_use_the_default_settings() -> None:
    with open(results.RESULTS_DIR / "timing.csv", encoding="utf-8", newline="") as file:
        seconds = [
            float(row["seconds"]) for row in csv.DictReader(file)
            if row["agent"] == "learned" and row["n_simulations"] == "1000"
            and float(row["rollout_moves"]) == 4 and float(row["n_worlds"]) == 10
        ]
    table = results.time_per_move().set_index("simulations")
    assert table.learned["1,000"] == pytest.approx(1000 * sum(seconds) / len(seconds))
    assert results.speed_ratio() == pytest.approx(
        table.ismcts["1,000"] / table.learned["1,000"]
    )


def test_a_lead_is_worth_more_than_half() -> None:
    leads = results.value_of_leads()
    assert (leads.expected > 50).all()
    assert ValueFunction.load().predict([0.0] * 16) == 0.5


def test_sentences_of_the_page_are_true() -> None:
    """The Results page writes these conclusions in words."""
    sweep = results.simulations_sweep()
    assert sweep.omniscient_rate.iloc[0] > sweep.ismcts_rate.iloc[-1]
    duel = results.matchup("final", "learned", "ismcts")
    assert duel.low < 100 * (1 - duel.drawn / duel.rounds) / 2 < duel.high
    assert results.speed_ratio() > 2
