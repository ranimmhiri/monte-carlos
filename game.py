"""Règles de la Chkobba : cartes, donne et coups légaux."""

import random
from dataclasses import dataclass, field

SUITS = ("D", "C", "P", "T")  # carreau, coeur, pique, trèfle
RANKS = tuple(range(1, 11))  # 8 = dame, 9 = valet, 10 = roi
HAND_SIZE = 3
TABLE_SIZE = 4


@dataclass(frozen=True, order=True)
class Card:
    rank: int
    suit: str


@dataclass(frozen=True)
class Move:
    """Carte jouée et cartes capturées (`capture` vide : la carte est posée)."""

    card: Card
    capture: frozenset[Card] = frozenset()


@dataclass(frozen=True)
class Rules:
    forced_capture: bool = True
    target_score: int = 11


def new_deck() -> list[Card]:
    """Les 40 cartes, toujours dans le même ordre."""
    return [Card(rank, suit) for suit in SUITS for rank in RANKS]


def find_sums(cards: list[Card], target: int) -> list[list[Card]]:
    """Toutes les combinaisons de `cards` dont la somme vaut `target`.

    L'ordre du résultat ne dépend que de l'ordre de `cards`. On abandonne une
    branche dès que la somme dépasse `target`.
    """
    if target == 0:
        return [[]]
    combinations = []
    for i, card in enumerate(cards):
        if card.rank <= target:
            for rest in find_sums(cards[i + 1:], target - card.rank):
                combinations.append([card] + rest)
    return combinations


def find_captures(card: Card, table: list[Card]) -> list[frozenset[Card]]:
    """Captures possibles avec `card` : une carte égale, sinon une somme."""
    equal_cards = [c for c in table if c.rank == card.rank]
    if equal_cards:
        return [frozenset([c]) for c in equal_cards]
    return [frozenset(cards) for cards in find_sums(table, card.rank)]


@dataclass
class ChkobbaState:
    """État complet d'une manche, cartes cachées comprises."""

    hands: list[list[Card]]
    table: list[Card]
    deck: list[Card]  # la prochaine carte distribuée est la dernière de la liste
    current_player: int = 0
    rules: Rules = field(default_factory=Rules)

    @classmethod
    def new(
        cls, rng: random.Random, first_player: int = 0, rules: Rules = Rules()
    ) -> "ChkobbaState":
        """Mélange le paquet une seule fois, puis distribue les mains et la table."""
        deck = new_deck()
        rng.shuffle(deck)
        state = cls([[], []], [], deck, first_player, rules)
        state._deal_hands()
        state.table = state._draw(TABLE_SIZE)
        return state

    def _draw(self, count: int) -> list[Card]:
        return [self.deck.pop() for _ in range(count)]

    def _deal_hands(self) -> None:
        self.hands = [self._draw(HAND_SIZE) for _ in range(2)]

    def legal_moves(self) -> list[Move]:
        """Coups du joueur courant, dans un ordre fixé par la main et la table."""
        moves = []
        for card in self.hands[self.current_player]:
            captures = find_captures(card, self.table)
            moves.extend(Move(card, capture) for capture in captures)
            if not captures or not self.rules.forced_capture:
                moves.append(Move(card))
        return moves
