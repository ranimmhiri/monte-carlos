"""Numbers shown on the Results page, all computed from the files in `results/`."""

from pathlib import Path

import pandas as pd

from agent_lab import NAMES
from experiments import wilson_interval
from value import FEATURE_NAMES, SCALES, ValueFunction

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def load(name: str) -> pd.DataFrame:
    return pd.read_csv(RESULTS_DIR / f"{name}.csv")


def outcome(rounds: pd.DataFrame) -> dict[str, float]:
    """Results of player 0, in rounds and in percent, with the 95% Wilson interval.

    The rate is wins / rounds played: a draw is not a win.
    """
    n = len(rounds)
    won, drawn = int((rounds.reward0 == 1).sum()), int((rounds.reward0 == 0.5).sum())
    low, high = wilson_interval(won, n)
    return {"rounds": n, "won": won, "drawn": drawn, "lost": n - won - drawn,
            "rate": 100 * won / n, "low": 100 * low, "high": 100 * high}


def matchups(name: str) -> pd.DataFrame:
    """One line per pair of agents of a result file, with the results of the first agent."""
    rows = [
        {"agent": agent, "opponent": opponent, **outcome(rounds)}
        for (agent, opponent), rounds in load(name).groupby(["p0_agent", "p1_agent"], sort=False)
    ]
    return pd.DataFrame(rows)


def matchup(name: str, agent: str, opponent: str) -> pd.Series:
    table = matchups(name)
    return table[(table.agent == agent) & (table.opponent == opponent)].iloc[0]


def against_greedy() -> pd.DataFrame:
    """The agents that search, against Greedy, on the same 400 deals."""
    table = matchups("final")
    table = table[table.opponent == "greedy"].sort_values("rate")
    return table.assign(name=table.agent.map(NAMES)).reset_index(drop=True)


def cost_of_hidden_cards() -> tuple[float, float, float]:
    """Win rate against Greedy: Omniscient minus ISMCTS, in points, with its 95% interval.

    The two agents played the same deals, so they are compared deal by deal.
    """
    rounds = load("final")
    rounds = rounds[rounds.p1_agent == "greedy"].set_index("seed")
    wins = {name: (group.reward0 == 1).astype(int) for name, group in rounds.groupby("p0_agent")}
    gap = 100 * (wins["omniscient"] - wins["ismcts"])
    margin = 1.96 * gap.std() / len(gap) ** 0.5
    return gap.mean(), gap.mean() - margin, gap.mean() + margin


def simulations_sweep() -> pd.DataFrame:
    """Win rate against Greedy by number of simulations: columns `<agent>_rate`, `_low`..."""
    rounds = load("sweep_simulations")
    rows: dict[int, dict[str, float]] = {}
    for (n_simulations, agent), group in rounds.groupby(["p0_n_simulations", "p0_agent"]):
        result = outcome(group)
        rows.setdefault(int(n_simulations), {}).update({
            f"{agent}_rate": result["rate"],
            f"{agent}_low": result["low"],
            f"{agent}_high": result["high"],
            f"{agent}_width": result["high"] - result["low"],
        })
    return with_labels(pd.DataFrame.from_dict(rows, orient="index"))


def time_per_move() -> pd.DataFrame:
    """Mean time per move, in milliseconds: one column per agent, default settings."""
    times = load("timing")
    # `rollout_moves` only exists for the learned agent, and `n_worlds` for the two ISMCTS.
    default = times.rollout_moves.isin([4]) | times.rollout_moves.isna()
    default &= times.n_worlds.isin([10]) | times.n_worlds.isna()
    times = times[default & times.n_simulations.notna()]
    means = times.groupby(["n_simulations", "agent"]).seconds.mean().unstack() * 1000
    return with_labels(means)


def with_labels(table: pd.DataFrame) -> pd.DataFrame:
    """Turn the numbers of simulations of the index into a text column, for a category axis."""
    table = table.sort_index()
    table.insert(0, "simulations", [f"{int(n):,}" for n in table.index])
    return table.reset_index(drop=True)


def speed_ratio(n_simulations: int = 1000) -> float:
    """How many times faster Learned ISMCTS is than ISMCTS, at equal simulations."""
    times = time_per_move().set_index("simulations").loc[f"{n_simulations:,}"]
    return times["ismcts"] / times["learned"]


def learning_curve() -> pd.DataFrame:
    return load("learning_curve")


def value_of_leads(progress: float = 0.5) -> pd.DataFrame:
    """Result the value function expects, in percent, with one single advantage.

    Everything else is equal between the players; `progress` is the part of the round played.
    """
    value = ValueFunction.load()
    leads = {"chkobbas": "1 chkobba", "haya": "the 7 of diamonds", "sevens": "one more 7",
             "sixes": "one more 6", "diamonds": "one more diamond", "cards": "one more card"}
    rows = []
    for name, label in leads.items():
        x = [0.0] * len(FEATURE_NAMES)
        x[FEATURE_NAMES.index(name)] = 1 / SCALES[name]
        x[FEATURE_NAMES.index(f"{name}*progress")] = progress / SCALES[name]
        rows.append({"lead": label, "expected": 100 * value.predict(x)})
    return pd.DataFrame(rows).sort_values("expected").reset_index(drop=True)
