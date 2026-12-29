"""Experiments: plays rounds in parallel and saves the raw results as CSV.

    python src/experiments.py trial          small trial, to estimate how long the rest will take
    python src/experiments.py exploration    how the game behaves (notebook 1)
    python src/experiments.py tuning         parameter sweeps (notebooks 2 and 3)
    python src/experiments.py final          final matches, once the settings are chosen
    python src/experiments.py timing         time per move, on an idle computer
    python src/experiments.py training       training settings (notebook 3)

An existing result file is never recomputed: delete it first.
"""

import csv
import math
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

from agents import (
    GreedyAgent,
    ISMCTSAgent,
    LearnedISMCTS,
    OmniscientMCTS,
    Player,
    RandomAgent,
    choose_move,
    play_round,
)
from game import Card, ChkobbaState
from train import EPSILON, FIRST_LEARNING_RATE, N_ROUNDS, N_VALIDATION_ROUNDS
from train import random_round_samples, train

RESULTS = Path(__file__).resolve().parent.parent / "results"
N_WORKERS = max(1, (os.cpu_count() or 2) // 2)  # half of the cores stay free
N_EXPLORATION, N_TUNING, N_FINAL = 2000, 200, 400

Row = dict[str, object]


# --- Description of the experiments ---


@dataclass(frozen=True)
class AgentConfig:
    """An agent and its parameters; None when the agent does not have that parameter."""

    name: str
    n_simulations: int | None = None
    c: float | None = None
    n_worlds: int | None = None
    rollout_moves: int | None = None

    def build(self) -> Player:
        settings = {k: v for k, v in asdict(self).items() if k != "name" and v is not None}
        return AGENT_TYPES[self.name](**settings)


AGENT_TYPES = {
    "random": RandomAgent,
    "greedy": GreedyAgent,
    "omniscient": OmniscientMCTS,
    "ismcts": ISMCTSAgent,
    "learned": LearnedISMCTS,
}
RANDOM = AgentConfig("random")
GREEDY = AgentConfig("greedy")


def omniscient(n_simulations: int = 1000, c: float = 1.41) -> AgentConfig:
    return AgentConfig("omniscient", n_simulations, c)


def ismcts(n_simulations: int = 1000, c: float = 1.41, n_worlds: int = 10) -> AgentConfig:
    return AgentConfig("ismcts", n_simulations, c, n_worlds)


def learned(n_simulations: int = 1000, rollout_moves: int = 4) -> AgentConfig:
    return AgentConfig("learned", n_simulations, 1.41, 10, rollout_moves)


@dataclass(frozen=True)
class Matchup:
    """`agent0` against `agent1`. The seeds are `phase:0`, `phase:1`, etc.

    Two matchups of the same phase therefore use the same deals.
    """

    phase: str
    agent0: AgentConfig
    agent1: AgentConfig
    n_rounds: int


SIMULATIONS = (50, 100, 250, 500, 1000, 2000)


def against_greedy(*configs: AgentConfig) -> list[Matchup]:
    return [Matchup("tuning", config, GREEDY, N_TUNING) for config in configs]


EXPLORATION = [
    Matchup("explore", RANDOM, RANDOM, N_EXPLORATION),
    Matchup("explore", GREEDY, GREEDY, N_EXPLORATION),
    Matchup("explore", GREEDY, RANDOM, N_EXPLORATION),
]
# The default values (c = 1.41, 4 moves, 10 worlds) at 500 simulations are already
# played in `sweep_simulations`: the other sweeps do not repeat them.
SWEEPS = {
    "sweep_simulations": against_greedy(
        *(agent(n) for agent in (ismcts, omniscient, learned) for n in SIMULATIONS)
    ),
    "sweep_c": against_greedy(
        *(agent(500, c) for agent in (ismcts, omniscient) for c in (0.3, 0.7, 2.0, 3.0))
    ),
    "sweep_rollout_moves": against_greedy(*(learned(500, moves) for moves in (0, 2, 8, 16))),
    "sweep_n_worlds": against_greedy(*(ismcts(500, 1.41, n) for n in (1, 5, 20, 50))),
}
FINALS = {
    "final": [
        Matchup("final", agent0, agent1, N_FINAL)
        for agent0, agent1 in (
            (omniscient(), RANDOM),
            (omniscient(), GREEDY),
            (ismcts(), RANDOM),
            (ismcts(), GREEDY),
            (ismcts(), omniscient()),
            (learned(), GREEDY),
            (learned(), ismcts()),
        )
    ]
}


# --- Rounds ---


def player_columns(player: int, config: AgentConfig, final: ChkobbaState) -> Row:
    """Parameters, score and playing style of a player."""
    pile = final.piles[player]
    columns: Row = {"agent": config.name, **asdict(config)}
    del columns["name"]
    columns["score"] = final.scores()[player]
    columns["n_cards"] = len(pile)
    columns["n_diamonds"] = sum(card.suit == "D" for card in pile)
    columns |= {f"point_{name}": points for name, points in final.score_details(player).items()}
    return {f"p{player}_{name}": value for name, value in columns.items()}


def play_task(task: tuple[Matchup, int]) -> Row:
    """Play round number `index` of a matchup and return its row of results."""
    matchup, index = task
    seed, first_player = f"{matchup.phase}:{index}", index % 2
    configs = (matchup.agent0, matchup.agent1)
    final = play_round(configs[0].build(), configs[1].build(), seed, first_player)
    return {
        "phase": matchup.phase,
        "seed": seed,
        "first_player": first_player,
        "reward0": final.reward(0),
        **player_columns(0, configs[0], final),
        **player_columns(1, configs[1], final),
    }


def write_csv(path: Path, rows: list[Row]) -> None:
    """Write a temporary file first: a sudden stop does not leave a partial CSV."""
    path.parent.mkdir(exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def run_matchups(name: str, matchups: list[Matchup], folder: Path = RESULTS) -> None:
    """Play all the matchups in parallel and save one line per round."""
    path = folder / f"{name}.csv"
    if path.exists():
        print(f"{path.name} already exists: nothing to do")
        return
    tasks = [(matchup, i) for matchup in matchups for i in range(matchup.n_rounds)]
    start = time.perf_counter()
    with ProcessPoolExecutor(N_WORKERS) as pool:
        rows = []
        for row in pool.map(play_task, tasks, chunksize=4):
            rows.append(row)
            if len(rows) % 200 == 0:
                minutes = (time.perf_counter() - start) / 60
                print(f"{name}: {len(rows)}/{len(tasks)} rounds, {minutes:.1f} min", flush=True)
    write_csv(path, rows)


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson confidence interval for a proportion (95% by default)."""
    if n == 0:
        raise ValueError("At least one observation is needed")
    p = successes / n
    center = (p + z * z / (2 * n)) / (1 + z * z / n)
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, center - margin), min(1.0, center + margin)


# --- Exploration ---


def show_cards(cards: list[Card]) -> str:
    return " ".join(f"{card.rank}{card.suit}" for card in cards)


def replay(matchup: Matchup, index: int) -> list[Row]:
    """Replay a round move by move, recording the position before each move."""
    seed, first_player = f"{matchup.phase}:{index}", index % 2
    final = play_round(matchup.agent0.build(), matchup.agent1.build(), seed, first_player)
    state = ChkobbaState.new(random.Random(f"{seed}:deal"), first_player)
    rows = []
    for number, move in enumerate(final.history, start=1):
        player = state.current_player
        row: Row = {
            "seed": seed,
            "agent0": matchup.agent0.name,
            "agent1": matchup.agent1.name,
            "move": number,
            "player": player,
            "n_legal_moves": len(state.legal_moves()),
            "hand": show_cards(state.hands[player]),
            "table": show_cards(state.table),
            "card": show_cards([move.card]),
            "capture": show_cards(sorted(move.capture)),
        }
        chkobbas = state.chkobbas[player]
        state.apply(move)
        row["chkobba"] = state.chkobbas[player] - chkobbas
        rows.append(row)
    return rows


def legal_move_counts(matchup: Matchup, index: int) -> Row:
    """Number of legal moves at each of the 36 moves of a round."""
    rows = replay(matchup, index)
    names = {name: rows[0][name] for name in ("seed", "agent0", "agent1")}
    return names | {f"move_{row['move']}": row["n_legal_moves"] for row in rows}


def run_exploration() -> None:
    run_matchups("exploration", EXPLORATION)
    # The first seed, chosen in advance: the example is not cherry-picked.
    write_csv(RESULTS / "example_round.csv", replay(EXPLORATION[2], 0))
    counts = [legal_move_counts(matchup, i) for matchup in EXPLORATION for i in range(500)]
    write_csv(RESULTS / "exploration_legal_moves.csv", counts)


# --- Time per move ---


def timing_positions(n_rounds: int = 3) -> list[ChkobbaState]:
    """Positions with a real choice, taken every 4 moves from rounds between greedy agents."""
    positions = []
    for i in range(n_rounds):
        seed = f"timing:{i}"
        final = play_round(GreedyAgent(), GreedyAgent(), seed, i % 2)
        state = ChkobbaState.new(random.Random(f"{seed}:deal"), i % 2)
        for number, move in enumerate(final.history):
            if number % 4 == i % 4 and len(state.legal_moves()) > 1:
                positions.append(state.clone())
            state.apply(move)
    return positions


def run_timing(n_repeats: int = 3) -> None:
    """A single process, on the same positions for all the agents.

    The agents take turns and we keep the fastest of `n_repeats` tries, so a pause or a
    slowdown of the computer does not penalise one agent.
    """
    path = RESULTS / "timing.csv"
    if path.exists():
        print(f"{path.name} already exists: nothing to do")
        return
    positions = timing_positions()
    configs = [GREEDY]
    configs += [agent(n) for agent in (ismcts, omniscient, learned) for n in SIMULATIONS]
    configs += [learned(500, moves) for moves in (0, 2, 8, 16)]
    configs += [ismcts(500, 1.41, n) for n in (1, 5, 20, 50)]
    agents = [config.build() for config in configs]
    best: dict[tuple[int, int], float] = {}
    for repeat in range(n_repeats):
        for i, position in enumerate(positions):
            for j, agent in enumerate(agents):
                start = time.perf_counter()
                choose_move(agent, position, random.Random(i))
                seconds = time.perf_counter() - start
                best[j, i] = min(seconds, best.get((j, i), math.inf))
        print(f"try {repeat + 1}/{n_repeats}", flush=True)
    rows = []
    for (j, i), seconds in sorted(best.items()):
        settings = asdict(configs[j])
        rows.append({"agent": settings.pop("name"), **settings, "position": i,
                     "move": len(positions[i].history) + 1, "seconds": seconds})
    write_csv(path, rows)


# --- Training settings ---

TRAINING_BASE = {
    "epsilon": EPSILON, "first_learning_rate": FIRST_LEARNING_RATE, "use_progress": True,
}
TRAINING_VARIANTS = [
    {},
    {"epsilon": 0.0},
    {"epsilon": 0.3},
    {"first_learning_rate": 0.01},
    {"first_learning_rate": 0.2},
    {"use_progress": False},
]


def train_variant(variant: dict[str, float]) -> list[Row]:
    """Learning curve when a single setting changes from the baseline."""
    settings = TRAINING_BASE | variant
    _, curve = train(N_ROUNDS, random_round_samples(N_VALIDATION_ROUNDS, "validation"), **settings)
    return [{**settings, "training_rounds": n, "validation_mse": mse} for n, mse in curve]


def run_training_sweep() -> None:
    path = RESULTS / "sweep_training.csv"
    if path.exists():
        print(f"{path.name} already exists: nothing to do")
        return
    with ProcessPoolExecutor(min(N_WORKERS, len(TRAINING_VARIANTS))) as pool:
        curves = list(pool.map(train_variant, TRAINING_VARIANTS))
    write_csv(path, [row for curve in curves for row in curve])


# --- Trial and command line ---


def timed_task(task: tuple[Matchup, int]) -> float:
    start = time.perf_counter()
    play_task(task)
    return time.perf_counter() - start


def run_trial(n_rounds: int = 2) -> None:
    """Play a few rounds of each matchup, on other seeds, and extrapolate the duration."""
    for name, matchups in (SWEEPS | FINALS).items():
        trial = [Matchup("trial", m.agent0, m.agent1, m.n_rounds) for m in matchups]
        tasks = [(matchup, i) for matchup in trial for i in range(n_rounds)]
        with ProcessPoolExecutor(N_WORKERS) as pool:
            seconds = list(pool.map(timed_task, tasks))
        total = sum(s / n_rounds * matchup.n_rounds for s, (matchup, _) in zip(seconds, tasks))
        print(f"{name}: about {total / N_WORKERS / 60:.0f} min", flush=True)


def main() -> None:
    commands = {
        "trial": run_trial,
        "exploration": run_exploration,
        "tuning": lambda: [run_matchups(name, m) for name, m in SWEEPS.items()],
        "final": lambda: [run_matchups(name, m) for name, m in FINALS.items()],
        "timing": run_timing,
        "training": run_training_sweep,
    }
    if len(sys.argv) != 2 or sys.argv[1] not in commands:
        print(__doc__)
        return
    commands[sys.argv[1]]()


if __name__ == "__main__":
    main()
