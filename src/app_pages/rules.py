"""Rules of Chkobba, for someone who has never played."""

import random
from pathlib import Path

import streamlit as st

from game import Card, ChkobbaState, Move
from page_layout import framed_buttons, section
from rules_demo import NAMES as DEMO_NAMES
from rules_demo import STEPS, demo_state, score_rows
from table_component import (
    card_image,
    describe_move,
    example_data,
    game_table,
    open_data,
    played_move,
    score_html,
)

BANNER = Path(__file__).resolve().parent.parent.parent / "layouts" / "items" / "Chkobba Royale.png"
TABLE_KEY = "rules_table"
FIRST_TABLE = [Card(2, "D"), Card(3, "C"), Card(5, "P"), Card(7, "T")]
FIRST_HAND = [Card(5, "D"), Card(9, "C"), Card(10, "P")]
NEXT_PAGES = (
    ("src/app_pages/mind.py", "See how an agent thinks", "Follow one decision, from the hands it "
     "imagines to the card it plays."),
    ("src/app_pages/duel.py", "Watch two agents play", "Every hand is visible, and you see why each "
     "card is played."),
    ("src/app_pages/results.py", "Read the results", "What do hidden cards really cost? The answer "
     "after thousands of rounds."),
)


def new_try() -> None:
    """Put other cards on the table; the first ones are always the same example."""
    number = st.session_state.get("rules_try", -1) + 1
    if number == 0:
        # The other hand and the deck are not shown: only the hand and the table matter here.
        state = ChkobbaState([list(FIRST_HAND), [Card(1, "D")]], list(FIRST_TABLE), [])
    else:
        state = ChkobbaState.new(random.Random(f"rules:{number}"))
    st.session_state.rules_try = number
    st.session_state.rules_state = state
    st.session_state.rules_move = None


def try_move() -> None:
    played = played_move(TABLE_KEY)
    moves = st.session_state.rules_state.legal_moves()
    if played and st.session_state.rules_move is None and 0 <= played[0] < len(moves):
        st.session_state.rules_move = moves[played[0]]


def explain(move: Move, table: list[Card]) -> str:
    if not move.capture:
        return (f"**{describe_move(move)}.** No card is equal to it and no cards add up to "
                f"{move.card.rank}, so there is nothing to take.")
    text = f"**{describe_move(move)}.** You win {len(move.capture) + 1} cards."
    if len(move.capture) == len(table):
        text += " The table is empty: in a real round, that is a **chkobba**, worth 1 point!"
    return text


def round_steps() -> str:
    """The course of a round, in four pictures."""
    backs = '<div class="card-back"></div>' * 3
    table = "".join(card_image(card) for card in FIRST_TABLE[:3])
    hand = "".join(card_image(card) for card in FIRST_HAND)
    end = "".join(card_image(Card(rank, suit)) for rank, suit in ((8, "P"), (2, "D")))
    steps = (
        (table, "Deal", "4 cards face up on the table, and 3 cards in each hand."),
        (hand, "Play", "In turn, each player plays one card and takes what it can."),
        (backs, "Deal again", "When both hands are empty, 3 new cards each. Six deals in all."),
        (end, "Finish", "The last player who captured also takes the cards left on the table."),
    )
    items = "".join(
        f'<li><div class="fan">{cards}</div><h3>{title}</h3><p>{text}</p></li>'
        for cards, title, text in steps
    )
    return f'<ol class="royale steps">{items}</ol>'


def pips(kind: str, won: int, total: int) -> str:
    """Small shapes that show a majority, such as 21 cards out of 40."""
    shapes = '<i class="won"></i>' * won + "<i></i>" * (total - won)
    return f'<div class="pips {kind}" role="img" aria-label="{won} out of {total}">{shapes}</div>'


def four(rank: int) -> str:
    cards = "".join(card_image(Card(rank, suit)) for suit in "DCPT")
    return f'<div class="four">{cards}</div>'


def score_sheet() -> str:
    """The five ways to score, each with a picture, a goal and the reason why it matters."""
    chkobba = (f'<div class="sum">{card_image(Card(7, "C"))} = {card_image(Card(4, "P"))} + '
               f'{card_image(Card(3, "T"))}</div>')
    points = (
        ("haya", card_image(Card(7, "D")), "Haya",
         "Capture the 7 of diamonds.",
         "The star of the game, and the crowned card of our picture. One single card gives a "
         "whole point. It also counts as a card, a diamond and a 7, so it helps you with the "
         "next three points too.", "point"),
        ("", pips("forty", 21, 40), "Cards",
         "Capture more than half of the deck: 21 cards or more.",
         "The deck has 40 cards. With 20 each, nobody gets the point.", "point"),
        ("", pips("ten", 6, 10), "Diamonds",
         "Capture more than half of the diamonds: 6 or more.",
         "There are 10 diamonds. This is why players prefer to take a diamond when they can "
         "choose.", "point"),
        ("", four(7) + four(6), "Bermila",
         "Capture more 7s than your opponent.",
         "There are four 7s. If you have two each, count the 6s instead. If the 6s are level "
         "too, nobody gets the point.", "point"),
        ("", chkobba, "Chkobba",
         "Take every card on the table in one capture.",
         "It gave its name to the game. Here the table held a 4 and a 3: a 7 takes both and "
         "leaves it empty. You can do it several times in a round. Only the very last card of "
         "the round does not count.", "each time"),
    )
    rows = "".join(
        f'<div class="point {kind}"><div class="picture">{picture}</div>'
        f'<div><h3>{name}</h3><p class="goal">{goal}</p><p>{text}</p></div>'
        f'<div class="coin">1<small>{unit}</small></div></div>'
        for kind, picture, name, goal, text, unit in points
    )
    return f'<div class="royale sheet">{rows}</div>'


def score_table(state: ChkobbaState) -> str:
    """Scores of the replay."""
    lines = [(row.name, "", row.counts, row.points) for row in score_rows(state)]
    return score_html(lines, DEMO_NAMES, "Final score" if state.is_terminal() else "Points so far")


def move_replay(step: int) -> None:
    st.session_state.rules_step = step
    if step == 0:
        # A new number makes the table deal its cards again.
        st.session_state.rules_replay = st.session_state.get("rules_replay", 0) + 1


def show_replay() -> None:
    """The last six cards of a round, one click at a time."""
    step = st.session_state.get("rules_step", 0)
    state = demo_state(step)
    st.space("small")
    st.subheader("See it happen: the last six cards of a round")
    table, scores = st.columns([1.7, 1], gap="large", vertical_alignment="center")
    with table:
        replay = st.session_state.get("rules_replay", 0)
        game_table(open_data(state, f"replay-{replay}", *DEMO_NAMES), "rules_replay_table")
    with scores:
        if step == 0:
            st.markdown("You are at the bottom. Both players have already captured many cards. "
                        "**Can you find the chkobba?**")
        else:
            st.markdown(STEPS[step - 1][1])
        st.html(score_table(state))
        if step < len(STEPS):
            with framed_buttons("replay"):
                st.button("Play the first card" if step == 0 else "Play the next card",
                          key="rules_next", width="stretch", on_click=move_replay,
                          args=(step + 1,))
        else:
            st.markdown("Each golden cell is a point. **You win this round.**")
            with framed_buttons("quiet_replay"):
                st.button("Watch it again", key="rules_again", width="stretch",
                          on_click=move_replay, args=(0,))


if "rules_state" not in st.session_state:
    new_try()

state: ChkobbaState = st.session_state.rules_state
move: Move | None = st.session_state.rules_move
moves = state.legal_moves() if move is None else []

intro, picture = st.columns([1, 1.15], gap="medium", vertical_alignment="center")
with intro:
    st.title("Chkobba :yellow[Royale]", anchor=False)
    st.markdown(
        "Chkobba (شكبّة, say *shkob-ba*) is the card game of Tunisian cafés. Two players, 40 "
        "cards, and one idea: play a card from your hand to **capture the cards on the table**. "
        "What you capture earns points, and the first to reach 11 wins.\n\n"
        "Never played? This page takes two minutes."
    )
    with framed_buttons("start"):
        st.page_link("src/app_pages/play.py", label="I know the rules, let me play")
with picture.container(key="hero_image"):
    st.image(str(BANNER), width="stretch",
             alt="Chkobba Royale: a crowned 7 of diamonds holding its cards")

with section(
    "Knowing the cards",
    "From the ace to the 7, a card is worth its number.\n\n"
    "Then comes the surprise: the queen is worth 8 and the jack 9, so the queen comes **before** "
    "the jack.",
):
    values = "".join(f"<div>{card_image(Card(rank, 'C'))}<b>{rank}</b></div>"
                     for rank in range(1, 11))
    st.html(f'<div class="royale values">{values}</div>')

with section(
    "Playing a round",
    "One round uses the whole deck, 3 cards at a time. You never see your opponent's hand.",
):
    st.html(round_steps())

with section(
    "Taking cards",
    "Play one card. The first line that fits decides:\n\n"
    "1. **Same value** on the table: take that card.\n"
    "2. **Otherwise, a sum:** take cards that add up to yours.\n"
    "3. **Otherwise,** your card stays on the table.\n\n"
    "If you can take, you must. If there are several ways, you choose.\n\n"
    "**Try it:** point at a card in your hand to see what it takes, then click it.",
):
    game_table(
        example_data(f"try-{st.session_state.rules_try}", state.hands[0], state.table, moves),
        TABLE_KEY,
        try_move,
    )
    if move is not None:
        st.markdown(explain(move, state.table))
    with framed_buttons("quiet_try"):
        st.button("Try other cards", on_click=new_try, key="rules_other")

with section(
    "Counting points",
    "At the end of a round, each player looks at the cards they captured. There are "
    "**five ways to score**.\n\n"
    "The first four give 1 point to one player, or to nobody if it is a tie. A chkobba gives 1 "
    "point every time.\n\n"
    "Then a new round starts. The match ends when a player has at least 11 points and is in the "
    "lead.",
):
    st.html(score_sheet())

show_replay()

with section(
    "Facing the AI",
    "In chess, both players see everything. Here, the opponent's hand and the order of the deck "
    "are hidden.\n\n"
    "So our agents imagine many possible hands, play hundreds of random endings, and keep the move "
    "that works best. This is *Monte Carlo Tree Search*.",
):
    for column, (page, label, text) in zip(st.columns(3), NEXT_PAGES):
        with column, framed_buttons(f"next_{label}", height="stretch",
                                    vertical_alignment="distribute"):
            st.markdown(text)
            st.page_link(page, label=label, width="stretch")

st.space("medium")
st.caption(
    "Card images: [Vector Playing Cards](https://github.com/notpeter/Vector-Playing-Cards), "
    "original artwork by Byron Knoll, public domain."
)
