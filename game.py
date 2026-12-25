"""Règles de la Chkobba : cartes, donne, coups légaux, déroulement, score et information cachée."""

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


def match_winner(totals: tuple[int, int], rules: Rules) -> int | None:
    """Vainqueur du match, ou None s'il faut jouer une autre manche."""
    if totals[0] == totals[1] or max(totals) < rules.target_score:
        return None
    return 0 if totals[0] > totals[1] else 1


def bermila_key(pile: list[Card]) -> tuple[int, int]:
    """Nombre de 7, puis nombre de 6 : l'ordre des tuples départage les égalités."""
    return sum(c.rank == 7 for c in pile), sum(c.rank == 6 for c in pile)


@dataclass(frozen=True)
class Obs:
    """Ce que `player` sait de la manche ; les cartes cachées ne sont que comptées."""

    player: int
    hand: tuple[Card, ...]
    table: tuple[Card, ...]
    piles: tuple[tuple[Card, ...], tuple[Card, ...]]
    chkobbas: tuple[int, int]
    last_capturer: int | None
    current_player: int
    history: tuple[Move, ...]  # les joueurs alternent : le dernier coup est de l'autre
    rules: Rules
    opponent_hand_size: int
    deck_size: int

    def is_last_move(self) -> bool:
        """Vrai au 36e coup, où vider la table n'est pas une chkobba."""
        return self.deck_size == 0 and len(self.hand) + self.opponent_hand_size == 1


@dataclass
class ChkobbaState:
    """État complet d'une manche, cartes cachées comprises."""

    hands: list[list[Card]]
    table: list[Card]
    deck: list[Card]  # la prochaine carte distribuée est la dernière de la liste
    current_player: int = 0
    rules: Rules = field(default_factory=Rules)
    piles: list[list[Card]] = field(default_factory=lambda: [[], []])
    chkobbas: list[int] = field(default_factory=lambda: [0, 0])
    last_capturer: int | None = None
    history: list[Move] = field(default_factory=list)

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

    def _is_legal(self, move: Move) -> bool:
        """Équivaut à `move in self.legal_moves()`, en n'examinant que la carte jouée."""
        if move.card not in self.hands[self.current_player]:
            return False
        captures = find_captures(move.card, self.table)
        if move.capture:
            return move.capture in captures
        return not captures or not self.rules.forced_capture

    def apply(self, move: Move) -> None:
        """Joue `move` en modifiant l'état ; lève ValueError si le coup est illégal."""
        if not self._is_legal(move):
            raise ValueError(f"Coup illégal : {move}")
        player = self.current_player
        self.hands[player].remove(move.card)
        self.history.append(move)
        if move.capture:
            self._capture(player, move)
        else:
            self.table.append(move.card)
        self.current_player = 1 - player
        if self.is_terminal():
            self._collect_leftovers()
        elif not any(self.hands):
            self._deal_hands()

    def _capture(self, player: int, move: Move) -> None:
        """Ramasse les cartes ; vider la table est une chkobba, sauf au dernier coup."""
        self.table = [c for c in self.table if c not in move.capture]
        # sorted() : l'ordre d'un frozenset change d'un processus à l'autre.
        self.piles[player] += [move.card] + sorted(move.capture)
        self.last_capturer = player
        if not self.table and not self.is_terminal():
            self.chkobbas[player] += 1

    def _collect_leftovers(self) -> None:
        """Fin de manche : le dernier à avoir capturé ramasse la table (sans chkobba)."""
        if self.last_capturer is not None:
            self.piles[self.last_capturer] += self.table
            self.table = []

    def is_terminal(self) -> bool:
        return not self.deck and not any(self.hands)

    def scores(self) -> tuple[int, int]:
        """Points de manche des joueurs 0 et 1, d'après les cartes déjà ramassées."""
        return self._score(0), self._score(1)

    def _score(self, player: int) -> int:
        pile = self.piles[player]
        points = self.chkobbas[player]
        points += len(pile) > 20
        points += sum(c.suit == "D" for c in pile) > 5
        points += Card(7, "D") in pile
        points += bermila_key(pile) > bermila_key(self.piles[1 - player])
        return points

    def reward(self, player: int) -> float:
        """1 si `player` gagne la manche, 0.5 en cas d'égalité, 0 s'il la perd."""
        if not self.is_terminal():
            raise ValueError("La récompense n'existe qu'en fin de manche")
        scores = self.scores()
        if scores[player] == scores[1 - player]:
            return 0.5
        return 1.0 if scores[player] > scores[1 - player] else 0.0

    def clone(self) -> "ChkobbaState":
        """Copie indépendante ; les cartes, non modifiables, sont partagées."""
        return ChkobbaState(
            [hand[:] for hand in self.hands],
            self.table[:],
            self.deck[:],
            self.current_player,
            self.rules,
            [pile[:] for pile in self.piles],
            self.chkobbas[:],
            self.last_capturer,
            self.history[:],
        )

    def observation(self, player: int) -> Obs:
        """La manche vue par `player`, sans les cartes cachées."""
        return Obs(
            player=player,
            hand=tuple(self.hands[player]),
            table=tuple(self.table),
            piles=(tuple(self.piles[0]), tuple(self.piles[1])),
            chkobbas=(self.chkobbas[0], self.chkobbas[1]),
            last_capturer=self.last_capturer,
            current_player=self.current_player,
            history=tuple(self.history),
            rules=self.rules,
            opponent_hand_size=len(self.hands[1 - player]),
            deck_size=len(self.deck),
        )


def unseen_cards(obs: Obs) -> list[Card]:
    """Cartes que le joueur n'a jamais vues, triées : main adverse et paquet confondus."""
    seen = {*obs.hand, *obs.table, *obs.piles[0], *obs.piles[1]}
    return sorted(card for card in new_deck() if card not in seen)


def determinize(obs: Obs, rng: random.Random) -> ChkobbaState:
    """Tire au hasard un état complet compatible avec `obs` (tirage uniforme)."""
    hidden = unseen_cards(obs)
    rng.shuffle(hidden)
    hands = [list(obs.hand), list(obs.hand)]
    hands[1 - obs.player] = hidden[: obs.opponent_hand_size]
    return ChkobbaState(
        hands=hands,
        table=list(obs.table),
        deck=hidden[obs.opponent_hand_size:],
        current_player=obs.current_player,
        rules=obs.rules,
        piles=[list(pile) for pile in obs.piles],
        chkobbas=list(obs.chkobbas),
        last_capturer=obs.last_capturer,
        history=list(obs.history),
    )
