"""Fonction de valeur V : estime le résultat d'une manche en cours, par apprentissage TD."""

import json
import math
from pathlib import Path

from game import Card, ChkobbaState

MODEL_PATH = Path(__file__).resolve().parent / "models" / "value.json"
HAYA = Card(7, "D")
N_PLAYED_CARDS = 36

# Chaque écart est divisé par une échelle, pour que tous aient un ordre de grandeur proche.
SCALES = {
    "cards": 10,
    "diamonds": 3,
    "sevens": 2,
    "sixes": 2,
    "haya": 1,
    "chkobbas": 2,
    "last_capturer": 1,
    "to_move": 1,
}
FEATURE_NAMES = [*SCALES, *(f"{name}*progress" for name in SCALES)]


def sign_for(owner: int | None, player: int) -> int:
    """+1 si `owner` est `player`, -1 si c'est l'adversaire, 0 si personne."""
    if owner is None:
        return 0
    return 1 if owner == player else -1


def pile_counts(pile: list[Card]) -> tuple[int, int, int, int, int]:
    """Nombre de cartes, de carreaux, de 7 et de 6, puis 1 si la haya est là."""
    diamonds = sevens = sixes = haya = 0
    for card in pile:
        is_diamond = card.suit == "D"
        diamonds += is_diamond
        if card.rank == 7:
            sevens += 1
            haya += is_diamond
        elif card.rank == 6:
            sixes += 1
    return len(pile), diamonds, sevens, sixes, haya


def features(state: ChkobbaState, player: int) -> list[float]:
    """Écarts entre `player` et son adversaire, puis les mêmes fois l'avancement.

    Seule l'information publique sert : des mains et du paquet, on ne lit que la taille.
    """
    mine = pile_counts(state.piles[player])
    theirs = pile_counts(state.piles[1 - player])
    differences = [a - b for a, b in zip(mine, theirs)]
    differences.append(state.chkobbas[player] - state.chkobbas[1 - player])
    differences.append(sign_for(state.last_capturer, player))
    differences.append(sign_for(state.current_player, player))
    scaled = [value / scale for value, scale in zip(differences, SCALES.values())]
    remaining = len(state.deck) + len(state.hands[0]) + len(state.hands[1])
    progress = 1 - remaining / N_PLAYED_CARDS
    return scaled + [value * progress for value in scaled]


class ValueFunction:
    """V(state, player) = sigmoïde(somme des poids * caractéristiques), sans biais.

    Échanger les joueurs change le signe des caractéristiques, donc V(0) + V(1) = 1.
    """

    def __init__(self, weights: list[float] | None = None) -> None:
        self.weights = [0.0] * len(FEATURE_NAMES) if weights is None else list(weights)

    def predict(self, x: list[float]) -> float:
        return 1 / (1 + math.exp(-sum(w * value for w, value in zip(self.weights, x))))

    def __call__(self, state: ChkobbaState, player: int) -> float:
        return self.predict(features(state, player))

    def update(self, x: list[float], target: float, learning_rate: float) -> None:
        """Rapproche la prédiction pour `x` de `target` (gradient de la perte logistique)."""
        step = learning_rate * (target - self.predict(x))
        self.weights = [w + step * value for w, value in zip(self.weights, x)]

    def save(self, path: Path, training: dict[str, float]) -> None:
        """Écrit les poids, avec les paramètres d'entraînement qui les ont produits."""
        path.parent.mkdir(exist_ok=True)
        content = {"weights": dict(zip(FEATURE_NAMES, self.weights)), "training": training}
        path.write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8", newline="\n")

    @classmethod
    def load(cls, path: Path = MODEL_PATH) -> "ValueFunction":
        weights = json.loads(path.read_text(encoding="utf-8"))["weights"]
        return cls([weights[name] for name in FEATURE_NAMES])
