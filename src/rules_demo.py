"""The last six cards of an invented round, replayed on the Rules page by the game engine."""

from dataclasses import dataclass

from game import Card, ChkobbaState, Move, bermila_key, new_deck

NAMES = ("You", "Opponent")
HANDS = (
    [Card(7, "T"), Card(7, "C"), Card(2, "D")],
    [Card(3, "T"), Card(8, "P"), Card(8, "C")],
)
TABLE = [Card(7, "D"), Card(4, "P")]
MY_DIAMONDS = {1, 3, 5, 8, 10}  # ranks of the diamonds already in my pile
MY_OTHER_CARDS = 9

# Each move, with what it teaches.
STEPS = (
    (Move(Card(7, "T"), frozenset({Card(7, "D")})),
     "**Your 7♣ takes the 7♦.** That is the haya, the best card of the game. It is also one more "
     "diamond and one more 7 for you."),
    (Move(Card(3, "T")),
     "**Your opponent has nothing to take with a 3**, so the card stays on the table, next to "
     "the 4."),
    (Move(Card(7, "C"), frozenset({Card(4, "P"), Card(3, "T")})),
     "**Chkobba!** 4 + 3 = 7, so your 7♥ takes both cards. The table is empty: 1 point at once."),
    (Move(Card(8, "P")),
     "**The table is empty, so there is nothing to take.** Your opponent must leave the queen."),
    (Move(Card(2, "D")),
     "**Your last card is the 2♦.** It takes nothing and stays on the table."),
    (Move(Card(8, "C"), frozenset({Card(8, "P")})),
     "**Queen takes queen.** The round is over. Your opponent captured last, so the 2♦ left on "
     "the table goes to them: that is their 21st card."),
)


@dataclass(frozen=True)
class ScoreRow:
    """One kind of point: what each player has so far, and who scores it."""

    name: str
    counts: tuple[str, str]
    points: tuple[int, int]


def demo_state(step: int) -> ChkobbaState:
    """The position after the first `step` moves."""
    in_play = {*HANDS[0], *HANDS[1], *TABLE}
    piles: list[list[Card]] = [[], []]
    others = 0
    for card in new_deck():
        if card in in_play:
            continue
        if card.suit == "D":
            mine = card.rank in MY_DIAMONDS
        else:
            mine = card.rank != 7 and others < MY_OTHER_CARDS
            others += mine
        piles[0 if mine else 1].append(card)
    state = ChkobbaState([list(hand) for hand in HANDS], list(TABLE), [], piles=piles,
                         chkobbas=[0, 1], last_capturer=1)
    for move, _ in STEPS[:step]:
        state.apply(move)
    return state


def score_rows(state: ChkobbaState) -> list[ScoreRow]:
    """The five kinds of points. Only the chkobbas are certain before the end of the round."""
    piles = state.piles
    sevens = [bermila_key(pile)[0] for pile in piles]
    haya = ["yes" if Card(7, "D") in pile else "no" for pile in piles]
    diamonds = [sum(card.suit == "D" for card in pile) for pile in piles]
    details = [state.score_details(player) for player in (0, 1)]
    counts = {
        "cards": ("Cards", [f"{len(pile)}" for pile in piles]),
        "diamonds": ("Diamonds", [f"{count}" for count in diamonds]),
        "haya": ("Haya", haya),
        "bermila": ("Bermila", [f"{count} sevens" if count != 1 else "1 seven"
                                for count in sevens]),
        "chkobbas": ("Chkobba", [f"{count}" for count in state.chkobbas]),
    }
    over = state.is_terminal()
    return [
        ScoreRow(name, (texts[0], texts[1]),
                 (details[0][key], details[1][key]) if over or key == "chkobbas" else (0, 0))
        for key, (name, texts) in counts.items()
    ]
