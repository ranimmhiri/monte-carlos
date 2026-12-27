"""Entraîne la fonction de valeur : l'agent joue contre lui-même (TD(0), epsilon-glouton)."""

import csv
import random
from pathlib import Path

from game import ChkobbaState, Move
from value import MODEL_PATH, ValueFunction, features

CURVE_PATH = Path(__file__).resolve().parent / "results" / "learning_curve.csv"
N_ROUNDS = 20_000
EPSILON = 0.1  # part de coups joués au hasard, pour découvrir d'autres positions
FIRST_LEARNING_RATE = 0.05
LAST_LEARNING_RATE = 0.001
N_VALIDATION_ROUNDS = 500
CURVE_STEP = 1000

Sample = tuple[list[float], float]  # caractéristiques d'une position, résultat final


def value_or_reward(state: ChkobbaState, player: int, value: ValueFunction) -> float:
    """Le vrai résultat si la manche est finie, sinon l'estimation."""
    return state.reward(player) if state.is_terminal() else value(state, player)


def choose_training_move(
    state: ChkobbaState, value: ValueFunction, epsilon: float, rng: random.Random
) -> Move:
    """Un coup au hasard avec probabilité `epsilon`, sinon celui qui mène à la meilleure valeur.

    Jouer un coup peut distribuer des cartes, mais la valeur ne les regarde pas.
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
    value: ValueFunction, seed: str, first_player: int, epsilon: float, learning_rate: float
) -> None:
    """Joue une manche et corrige V après chaque coup.

    On apprend du point de vue du joueur 0 ; par symétrie, cela suffit pour les deux.
    """
    state = ChkobbaState.new(random.Random(f"{seed}:deal"), first_player)
    rng = random.Random(f"{seed}:policy")
    while not state.is_terminal():
        x = features(state, 0)
        state.apply(choose_training_move(state, value, epsilon, rng))
        value.update(x, value_or_reward(state, 0, value), learning_rate)


def random_round_samples(n_rounds: int, name: str) -> list[Sample]:
    """Positions de manches jouées au hasard, jamais vues à l'entraînement."""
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


def train(n_rounds: int, validation: list[Sample]) -> tuple[ValueFunction, list[tuple[int, float]]]:
    """Renvoie la fonction apprise et la courbe (manches jouées, erreur de validation)."""
    value = ValueFunction()
    curve = [(0, mean_squared_error(value, validation))]
    for i in range(n_rounds):
        # Le pas diminue régulièrement : on apprend vite, puis on stabilise les poids.
        progress = i / n_rounds
        learning_rate = FIRST_LEARNING_RATE + progress * (LAST_LEARNING_RATE - FIRST_LEARNING_RATE)
        train_on_round(value, f"train:{i}", i % 2, EPSILON, learning_rate)
        if (i + 1) % CURVE_STEP == 0:
            curve.append((i + 1, mean_squared_error(value, validation)))
            print(f"{i + 1} manches : erreur {curve[-1][1]:.4f} (au départ {curve[0][1]:.4f})")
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
