"""CSV loading, tables and style shared by the three notebooks.

Nothing here plays a round: everything comes from the files in `results/`.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.axes import Axes

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from experiments import wilson_interval  # noqa: E402  (after the path is extended)

INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
# One colour per agent, the same in all the notebooks.
COLORS = {
    "ismcts": "#257de0",
    "omniscient": "#f47230",
    "learned": "#00b894",
    "greedy": "#f2a600",
    "random": "#ee7fac",
}
NAMES = {
    "ismcts": "ISMCTS",
    "omniscient": "Omniscient",
    "learned": "Learned ISMCTS",
    "greedy": "Greedy",
    "random": "Random",
}
SUITS = {"D": "♦", "C": "♥", "P": "♠", "T": "♣"}


def use_style() -> None:
    plt.rcParams.update({
        "figure.dpi": 110,
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": MUTED,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.edgecolor": GRID,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "axes.axisbelow": True,
        "grid.color": GRID,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "lines.linewidth": 2,
        "legend.frameon": False,
    })


def load(name: str) -> pd.DataFrame:
    return pd.read_csv(ROOT / "results" / f"{name}.csv")


def matchup_name(agent0: str, agent1: str) -> str:
    opponent = NAMES[agent1]
    return f"{NAMES[agent0]} against {opponent if agent1 == 'ismcts' else opponent.lower()}"


def outcome(rewards: pd.Series) -> dict[str, float]:
    """Wins, draws, losses and win rate with its Wilson interval.

    The rate is wins / rounds played: a draw is not a win.
    """
    n, wins, draws = len(rewards), int((rewards == 1).sum()), int((rewards == 0.5).sum())
    low, high = wilson_interval(wins, n)
    return {"rounds": n, "won": wins, "drawn": draws, "lost": n - wins - draws,
            "rate": wins / n, "low": low, "high": high}


def percent_table(table: pd.DataFrame) -> pd.DataFrame:
    """Replace the three numeric columns of the rate with readable text."""
    shown = table.drop(columns=["rate", "low", "high"])
    shown["win rate [95% CI]"] = [
        f"{100 * r.rate:.1f}% [{100 * r.low:.1f}, {100 * r.high:.1f}]" for r in table.itertuples()
    ]
    return shown


def plot_intervals(ax: Axes, table: pd.DataFrame, colors: list[str] | str = INK) -> None:
    """One dot and its interval per table row, with the rate written next to it."""
    colors = [colors] * len(table) if isinstance(colors, str) else colors
    for y, (row, color) in enumerate(zip(table.itertuples(), colors)):
        ax.plot([100 * row.low, 100 * row.high], [y, y], color=color, solid_capstyle="round")
        ax.plot(100 * row.rate, y, "o", color=color, markersize=9, markeredgecolor="white",
                markeredgewidth=2)
        ax.annotate(f"{100 * row.rate:.0f}%", (100 * row.high, y), xytext=(8, 0),
                    textcoords="offset points", va="center", color=INK)
    ax.set_yticks(range(len(table)), table.index)
    ax.tick_params(axis="y", colors=INK, length=0)
    ax.set_ylim(len(table) - 0.5, -0.5)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)


def pretty_cards(text: object) -> str:
    """"7D 10C" -> "7♦ K♥"; an empty cell stays empty."""
    if pd.isna(text):
        return ""
    ranks = {"8": "Q", "9": "J", "10": "K"}
    return " ".join(ranks.get(c[:-1], c[:-1]) + SUITS[c[-1]] for c in str(text).split())


# --- Notebooks 2 and 3 ---

COUNTS = {"rounds": int, "won": int, "drawn": int, "lost": int}


def outcomes(groups: dict[object, pd.DataFrame]) -> pd.DataFrame:
    """One `outcome` per group of rounds, from player 0's point of view."""
    return pd.DataFrame({key: outcome(df.reward0) for key, df in groups.items()}).T.astype(COUNTS)


def sweep(name: str, agent: str, parameter: str, default: int | float | None = None) -> pd.DataFrame:
    """Results of `agent` against greedy for each value of `parameter`.

    The default value, at 500 simulations, comes from the simulations sweep.
    """
    df = load(name)
    if default is not None:
        base = load("sweep_simulations")
        df = pd.concat([df, base[base.p0_n_simulations == 500]])
    df = df[df.p0_agent == agent]
    groups = {value: group for value, group in df.groupby(f"p0_{parameter}")}
    return outcomes(groups).rename_axis(parameter)


def plot_sweep(ax: Axes, table: pd.DataFrame, agent: str, x: pd.Series | None = None) -> None:
    """Win rate by parameter (or by `x`), with the 95% intervals."""
    x = table.index if x is None else x
    ax.fill_between(x, 100 * table.low, 100 * table.high, color=COLORS[agent], alpha=0.12,
                    linewidth=0)
    ax.plot(x, 100 * table.rate, "o-", color=COLORS[agent], label=NAMES[agent], markersize=8,
            markeredgecolor="white", markeredgewidth=1.5)


def time_per_move(agent: str, parameter: str) -> pd.Series:
    """Mean time per move (ms), measured alone, for each value of `parameter`."""
    df = load("timing")
    df = df[df.agent == agent]
    defaults = {"n_simulations": 500, "n_worlds": 10, "rollout_moves": 4}
    for name, value in defaults.items():
        if name != parameter and df[name].notna().any():
            df = df[df[name] == value]
    return 1000 * df.groupby(parameter).seconds.mean()


def ticks(ax: Axes, values: pd.Index, log: bool = False) -> None:
    """Ticks placed exactly on the tested values."""
    if log:
        ax.set_xscale("log")
    ax.set_xticks(list(values), [f"{v:g}" for v in values])
    ax.minorticks_off()


def paired_difference(first: pd.DataFrame, second: pd.DataFrame) -> str:
    """Win rate difference between two agents on the same deals, with its 95% CI.

    Comparing deal by deal removes part of the luck of the cards.
    """
    a = (first.set_index("seed").reward0 == 1).astype(int)
    b = (second.set_index("seed").reward0 == 1).astype(int)
    assert set(a.index) == set(b.index)
    gap = 100 * (a - b)
    margin = 1.96 * gap.std() / len(gap) ** 0.5
    return f"{gap.mean():+.1f} points [{gap.mean() - margin:+.1f}, {gap.mean() + margin:+.1f}]"


def style_table(groups: dict[str, tuple[pd.DataFrame, int]]) -> pd.DataFrame:
    """Playing style: for each name, the rounds and the number of the player observed."""
    rows = {}
    for name, (df, p) in groups.items():
        rows[name] = {
            "chkobbas per round": df[f"p{p}_point_chkobbas"].mean(),
            "haya (%)": 100 * df[f"p{p}_point_haya"].mean(),
            "cards won": df[f"p{p}_n_cards"].mean(),
            "cards point (%)": 100 * df[f"p{p}_point_cards"].mean(),
            "diamonds won": df[f"p{p}_n_diamonds"].mean(),
            "diamonds point (%)": 100 * df[f"p{p}_point_diamonds"].mean(),
            "bermila (%)": 100 * df[f"p{p}_point_bermila"].mean(),
            "mean score": df[f"p{p}_score"].mean(),
        }
    return pd.DataFrame(rows).T


def plot_style(table: pd.DataFrame, agents: list[str]) -> None:
    """One small chart per criterion, one bar per agent."""
    criteria = ["chkobbas per round", "haya (%)", "cards point (%)", "diamonds point (%)",
                "bermila (%)"]
    fig, axes = plt.subplots(1, len(criteria), figsize=(12, 0.9 + 0.42 * len(table)), sharey=True)
    for ax, name in zip(axes, criteria):
        bars = ax.barh(range(len(table)), table[name], height=0.55,
                       color=[COLORS[agent] for agent in agents])
        ax.bar_label(bars, fmt="%.2f" if "round" in name else "%.0f", padding=3, color=INK)
        ax.set_title(name, fontsize=9.5)
        ax.set_xlim(0, 1.3 * table[name].max())
        ax.set_xticks([])
        ax.grid(visible=False)
        ax.spines["bottom"].set_visible(False)
    axes[0].set_yticks(range(len(table)), table.index)
    axes[0].tick_params(axis="y", colors=INK, length=0)
    axes[0].set_ylim(len(table) - 0.5, -0.5)
    fig.tight_layout()
    plt.show()


def paired_style(first: pd.DataFrame, second: pd.DataFrame) -> pd.DataFrame:
    """Mean difference in points per round, by criterion, on the same deals (95% CI)."""
    a, b = first.set_index("seed"), second.set_index("seed")
    names = {"point_chkobbas": "chkobbas", "point_haya": "haya", "point_cards": "cards",
             "point_diamonds": "diamonds", "point_bermila": "bermila", "score": "total score"}
    rows = {}
    for column, name in names.items():
        gap = a[f"p0_{column}"] - b[f"p0_{column}"]
        margin = 1.96 * gap.std() / len(gap) ** 0.5
        rows[name] = f"{gap.mean():+.2f} [{gap.mean() - margin:+.2f}, {gap.mean() + margin:+.2f}]"
    return pd.Series(rows).to_frame("difference in points per round [95% CI]")
