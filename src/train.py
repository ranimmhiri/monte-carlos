"""Trains the value function: the agent plays against itself (TD(0), epsilon-greedy)."""

import csv
import random
from pathlib import Path

from game import ChkobbaState, Move
from value import MODEL_PATH, SCALES, ValueFunction, features

CURVE_PATH = Path(__file__).resolve().parent.parent / "results" / "learning_curve.csv"
N_ROUNDS = 20_000
EPSILON = 0.1  # share of random moves, to discover other positions
FIRST_LEARNING_RATE = 0.05
LAST_LEARNING_RATE = 0.001
N_VALIDATION_ROUNDS = 500
CURVE_STEP = 1000

Sample = tuple[list[float], float]  # features of a position, final result


def value_or_reward(state: ChkobbaState, player: int, value: ValueFunction) -> float:
    """The real result if the round is over, otherwise the estimate."""
    return state.reward(player) if state.is_terminal() else value(state, player)


def choose_training_move(
    state: ChkobbaState, value: ValueFunction, epsilon: float, rng: random.Random
) -> Move:
    """A random move with probability `epsilon`, otherwise the one leading to the best value.

    Playing a move may deal new cards, but the value does not look at them.
    """
    moves = state.legal_moves()
    if len(moves) == 1 or rng.random() < epsilon:
        return rng.choice(moves)
    scores = []
    for move in moves:
        after = state.clone()
        after.apply(move)
        scores.append(value_or_reward(after, state.current_player, value))
    best = max(scores)
    return rng.choice([move for move, score in zip(moves, scores) if score == best])


def train_on_round(
    value: ValueFunction,
    seed: str,
    first_player: int,
    epsilon: float,
    learning_rate: float,
    use_progress: bool = True,
) -> None:
    """Play a round and correct V after each move.

    We learn from player 0's point of view; by symmetry, this is enough for both players.
    Without `use_progress`, the weights linked to progress stay at zero.
    """
    state = ChkobbaState.new(random.Random(f"{seed}:deal"), first_player)
    rng = random.Random(f"{seed}:policy")
    while not state.is_terminal():
        x = features(state, 0)
        if not use_progress:
            x[len(SCALES):] = [0.0] * len(SCALES)
        state.apply(choose_training_move(state, value, epsilon, rng))
        value.update(x, value_or_reward(state, 0, value), learning_rate)


def random_round_samples(n_rounds: int, name: str) -> list[Sample]:
    """Positions from rounds played at random, never seen in training."""
    samples = []
    for i in range(n_rounds):
        rng = random.Random(f"{name}:{i}")
        state = ChkobbaState.new(rng, i % 2)
        positions = []
        while not state.is_terminal():
            positions.append(features(state, 0))
            state.apply(rng.choice(state.legal_moves()))
        samples += [(x, state.reward(0)) for x in positions]
    return samples


def mean_squared_error(value: ValueFunction, samples: list[Sample]) -> float:
    return sum((value.predict(x) - result) ** 2 for x, result in samples) / len(samples)


def train(
    n_rounds: int,
    validation: list[Sample],
    epsilon: float = EPSILON,
    first_learning_rate: float = FIRST_LEARNING_RATE,
    use_progress: bool = True,
) -> tuple[ValueFunction, list[tuple[int, float]]]:
    """Return the learned function and the curve (rounds played, validation error)."""
    value = ValueFunction()
    curve = [(0, mean_squared_error(value, validation))]
    for i in range(n_rounds):
        # The learning rate decreases steadily: learn fast first, then stabilise the weights.
        progress = i / n_rounds
        learning_rate = first_learning_rate + progress * (LAST_LEARNING_RATE - first_learning_rate)
        train_on_round(value, f"train:{i}", i % 2, epsilon, learning_rate, use_progress)
        if (i + 1) % CURVE_STEP == 0:
            curve.append((i + 1, mean_squared_error(value, validation)))
            print(f"{i + 1} rounds: error {curve[-1][1]:.4f} (at the start {curve[0][1]:.4f})")
    return value, curve


def save_curve(curve: list[tuple[int, float]], path: Path) -> None:
    path.parent.mkdir(exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["training_rounds", "validation_mse"])
        writer.writerows(curve)


def main() -> None:
    value, curve = train(N_ROUNDS, random_round_samples(N_VALIDATION_ROUNDS, "validation"))
    training = {
        "rounds": N_ROUNDS,
        "epsilon": EPSILON,
        "first_learning_rate": FIRST_LEARNING_RATE,
        "last_learning_rate": LAST_LEARNING_RATE,
    }
    value.save(MODEL_PATH, training)
    save_curve(curve, CURVE_PATH)


if __name__ == "__main__":
    main()
