"""Rules of Chkobba: cards, deal, legal moves, play, scoring and hidden information."""

import random
from dataclasses import dataclass, field

SUITS = ("D", "C", "P", "T")  # diamonds, hearts, spades, clubs
RANKS = tuple(range(1, 11))  # 8 = queen, 9 = jack, 10 = king
HAND_SIZE = 3
TABLE_SIZE = 4


@dataclass(frozen=True, order=True)
class Card:
    rank: int
    suit: str


@dataclass(frozen=True)
class Move:
    """Card played and cards captured (empty `capture`: the card is placed on the table)."""

    card: Card
    capture: frozenset[Card] = frozenset()


@dataclass(frozen=True)
class Rules:
    forced_capture: bool = True
    target_score: int = 11


def new_deck() -> list[Card]:
    """The 40 cards, always in the same order."""
    return [Card(rank, suit) for suit in SUITS for rank in RANKS]


def find_sums(cards: list[Card], target: int) -> list[list[Card]]:
    """All the combinations of `cards` that sum to `target`.

    The order of the result depends only on the order of `cards`. A branch is
    abandoned as soon as its sum exceeds `target`.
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
    """Possible captures with `card`: an equal card, otherwise a sum."""
    equal_cards = [c for c in table if c.rank == card.rank]
    if equal_cards:
        return [frozenset([c]) for c in equal_cards]
    return [frozenset(cards) for cards in find_sums(table, card.rank)]


def match_winner(totals: tuple[int, int], rules: Rules) -> int | None:
    """Winner of the match, or None if another round is needed."""
    if totals[0] == totals[1] or max(totals) < rules.target_score:
        return None
    return 0 if totals[0] > totals[1] else 1


def bermila_key(pile: list[Card]) -> tuple[int, int]:
    """Number of 7s, then number of 6s: tuple ordering breaks the ties."""
    return sum(c.rank == 7 for c in pile), sum(c.rank == 6 for c in pile)


@dataclass(frozen=True)
class Obs:
    """What `player` knows about the round; hidden cards are only counted."""

    player: int
    hand: tuple[Card, ...]
    table: tuple[Card, ...]
    piles: tuple[tuple[Card, ...], tuple[Card, ...]]
    chkobbas: tuple[int, int]
    last_capturer: int | None
    current_player: int
    history: tuple[Move, ...]  # players alternate: the last move is the other player's
    rules: Rules
    opponent_hand_size: int
    deck_size: int

    def is_last_move(self) -> bool:
        """True on the 36th move, where emptying the table is not a chkobba."""
        return self.deck_size == 0 and len(self.hand) + self.opponent_hand_size == 1


@dataclass
class ChkobbaState:
    """Full state of a round, hidden cards included."""

    hands: list[list[Card]]
    table: list[Card]
    deck: list[Card]  # the next card dealt is the last one in the list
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
        """Shuffle the deck once, then deal the hands and the table."""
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
        """Moves of the current player, in an order set by the hand and the table."""
        moves = []
        for card in self.hands[self.current_player]:
            captures = find_captures(card, self.table)
            moves.extend(Move(card, capture) for capture in captures)
            if not captures or not self.rules.forced_capture:
                moves.append(Move(card))
        return moves

    def _is_legal(self, move: Move) -> bool:
        """Same as `move in self.legal_moves()`, but only looks at the card played."""
        if move.card not in self.hands[self.current_player]:
            return False
        captures = find_captures(move.card, self.table)
        if move.capture:
            return move.capture in captures
        return not captures or not self.rules.forced_capture

    def apply(self, move: Move) -> None:
        """Play `move`, modifying the state; raise ValueError if the move is illegal."""
        if not self._is_legal(move):
            raise ValueError(f"Illegal move: {move}")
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
        """Take the cards; emptying the table is a chkobba, except on the last move."""
        self.table = [c for c in self.table if c not in move.capture]
        # sorted(): the order of a frozenset changes from one process to another.
        self.piles[player] += [move.card] + sorted(move.capture)
        self.last_capturer = player
        if not self.table and not self.is_terminal():
            self.chkobbas[player] += 1

    def _collect_leftovers(self) -> None:
        """End of round: the last player to capture takes the table (not a chkobba)."""
        if self.last_capturer is not None:
            self.piles[self.last_capturer] += self.table
            self.table = []

    def is_terminal(self) -> bool:
        return not self.deck and not any(self.hands)

    def scores(self) -> tuple[int, int]:
        """Round points of players 0 and 1, from the cards taken so far."""
        return sum(self.score_details(0).values()), sum(self.score_details(1).values())

    def score_details(self, player: int) -> dict[str, int]:
        """Points of `player`, criterion by criterion."""
        pile = self.piles[player]
        return {
            "cards": int(len(pile) > 20),
            "diamonds": int(sum(c.suit == "D" for c in pile) > 5),
            "haya": int(Card(7, "D") in pile),
            "bermila": int(bermila_key(pile) > bermila_key(self.piles[1 - player])),
            "chkobbas": self.chkobbas[player],
        }

    def reward(self, player: int) -> float:
        """1 if `player` wins the round, 0.5 for a draw, 0 for a loss."""
        if not self.is_terminal():
            raise ValueError("The reward only exists at the end of a round")
        scores = self.scores()
        if scores[player] == scores[1 - player]:
            return 0.5
        return 1.0 if scores[player] > scores[1 - player] else 0.0

    def clone(self) -> "ChkobbaState":
        """Independent copy; the cards are immutable, so they are shared."""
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
        """The round as seen by `player`, without the hidden cards."""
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
    """Cards the player has never seen, sorted: opponent's hand and deck together."""
    seen = {*obs.hand, *obs.table, *obs.piles[0], *obs.piles[1]}
    return sorted(card for card in new_deck() if card not in seen)


def determinize(obs: Obs, rng: random.Random) -> ChkobbaState:
    """Sample a full state compatible with `obs`, uniformly at random."""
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
