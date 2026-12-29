"""Cards and game table on screen, shared by the pages of the app.

The table is a small custom component: Python sends what to show, `frontend/table.js` draws and
animates it, and sends back the move that was clicked.
"""

import base64
import shutil
import time
from collections.abc import Callable
from pathlib import Path

import streamlit as st

from agent_lab import NAMES, Duel, Insight
from card_images import CARDS_DIR, card_filename
from game import Card, ChkobbaState, Move, Obs
from match_service import HUMAN, MatchView, MoveVotes, RoundSummary

ROOT = Path(__file__).resolve().parent.parent
FRONTEND_DIR = ROOT / "frontend"
STATIC_CARDS_DIR = ROOT / "static" / "cards"  # the only folder that Streamlit serves
CARDS_URL = "app/static/cards"
TROPHY = "data:image/svg+xml;base64," + base64.b64encode(
    (ROOT / "layouts" / "items" / "trophy.svg").read_bytes()
).decode()
CARD_BACK_CSS = (CARDS_DIR / "card_back.css").read_text(encoding="utf-8")

RANK_LABELS = {1: "A", 8: "Q", 9: "J", 10: "K"}
SUIT_LABELS = {"D": "♦", "C": "♥", "P": "♠", "T": "♣"}

Data = dict[str, object]


@st.cache_resource
def publish_cards() -> None:
    """Copy the card images to the served folder, once per start of the app."""
    shutil.copytree(CARDS_DIR, STATIC_CARDS_DIR, dirs_exist_ok=True)


def card_label(card: Card) -> str:
    """Card(8, "C") -> "Q♥" """
    return f"{RANK_LABELS.get(card.rank, card.rank)}{SUIT_LABELS[card.suit]}"


def card_data(card: Card) -> Data:
    return {
        "id": f"{card.rank}{card.suit}",
        "label": card_label(card),
        "src": f"{CARDS_URL}/{card_filename(card)}",
    }


def move_data(move: Move) -> Data:
    return {"card": card_data(move.card), "capture": [card_data(c) for c in sorted(move.capture)]}


def describe_move(move: Move) -> str:
    """Text such as "K♠ takes 3♥ + 7♣"."""
    if not move.capture:
        return f"{card_label(move.card)} is placed on the table"
    return f"{card_label(move.card)} takes {' + '.join(map(card_label, sorted(move.capture)))}"


def short_move(move: Move) -> str:
    """Text such as "K♠ takes 3♥ + 7♣" or "place A♣"."""
    return describe_move(move) if move.capture else f"place {card_label(move.card)}"


def position_data(obs: Obs, game_id: str, player: str, opponent: str) -> Data:
    """A position as one player sees it, with that player at the bottom. Nothing to click."""
    return {
        "game": game_id,
        "number": len(obs.history),
        "hand": [card_data(card) for card in obs.hand],
        "table": [card_data(card) for card in obs.table],
        "moves": [],
        "last": move_data(obs.history[-1]) if obs.history else None,
        "last_player": 0 if obs.current_player != obs.player else 1,
        "hint": None,
        "status": "",
        "player": player,
        "opponent": {"name": opponent, "cards": obs.opponent_hand_size},
        "deck": obs.deck_size,
        "piles": [
            {"cards": len(obs.piles[owner]), "chkobbas": obs.chkobbas[owner]}
            for owner in (obs.player, 1 - obs.player)
        ],
    }


def match_data(view: MatchView, game_id: str, opponent: str, hint: Move | None) -> Data:
    """What the browser receives during a match. It is built from the public view only."""
    ending = None  # sound of the end of the match
    if view.winner is not None:
        ending = "winner" if view.winner == HUMAN else "loser"
    return {
        **position_data(view.obs, f"{game_id}:{view.round_number}", "You", opponent),
        "ending": ending,
        "moves": [move_data(move) for move in view.legal_moves],
        "hint": view.legal_moves.index(hint) if hint in view.legal_moves else None,
        "status": None,
    }


def example_data(game_id: str, hand: list[Card], table: list[Card], moves: list[Move]) -> Data:
    """A table to try the rules on: no opponent, no deck."""
    return {
        "game": game_id,
        "number": 0,
        "hand": [card_data(card) for card in hand],
        "table": [card_data(card) for card in table],
        "moves": [move_data(move) for move in moves],
        "last": None,
        "last_player": None,
        "hint": None,
        "status": None,
        "player": None,
        "opponent": None,
        "deck": None,
        "piles": None,
    }


def duel_data(duel: Duel, game_id: str) -> Data:
    """A round between two agents, with every hand visible."""
    names = [NAMES[name] for name in duel.names]
    data = {**open_data(duel.state, game_id, *names), "ending": None, "result": None}
    if not duel.state.is_terminal():
        return data
    reward = duel.state.reward(0)
    if reward == 0.5:
        return {**data, "result": {"text": "It is a draw", "trophy": None}}
    if names[0] == names[1]:
        names = [f"{names[0]} (bottom)", f"{names[1]} (top)"]
    winner = names[0] if reward == 1 else names[1]
    # Nobody is the loser here: the only sound of the end is for the agent that wins.
    return {**data, "ending": "winner",
            "result": {"text": f"{winner} wins!", "trophy": TROPHY}}


def open_data(state: ChkobbaState, game_id: str, bottom: str, top: str) -> Data:
    """A position with every hand visible. Never used in a human's match."""
    if state.is_terminal():
        status = "The round is over"
    else:
        status = f"{(bottom, top)[state.current_player]} to play"
    return {
        "game": game_id,
        "number": len(state.history),
        "hand": [card_data(card) for card in state.hands[0]],
        "table": [card_data(card) for card in state.table],
        "moves": [],
        "last": move_data(state.history[-1]) if state.history else None,
        "last_player": 1 - state.current_player,
        "hint": None,
        "status": status,
        "player": bottom,
        "opponent": {
            "name": top,
            "cards": len(state.hands[1]),
            "hand": [card_data(card) for card in state.hands[1]],
        },
        "deck": len(state.deck),
        "piles": [
            {"cards": len(state.piles[player]), "chkobbas": state.chkobbas[player]}
            for player in (0, 1)
        ],
    }


def last_player(duel: Duel) -> int:
    """The players alternate on every move."""
    return 1 - duel.state.current_player


def votes_data(search_id: str, votes: tuple[MoveVotes, ...], chosen: Move) -> Data:
    """The votes of a search, the worlds already added up."""
    return {
        "id": search_id,
        "worlds": [],
        "moves": [
            {"label": short_move(vote.move), "visits": vote.visits,
             "expected": round(100 * vote.mean_reward)}
            for vote in votes
        ],
        "chosen": [vote.move for vote in votes].index(chosen),
        "total": sum(vote.visits for vote in votes),
    }


def insight_data(search_id: str, insight: Insight) -> Data:
    """The same, with the imagined worlds and the votes of each one."""
    worlds = []
    for world in insight.worlds:
        visits = {vote.move: vote.visits for vote in world.votes}
        worlds.append({
            "hand": [card_data(card) for card in world.opponent_hand],
            "visits": [visits.get(vote.move, 0) for vote in insight.votes],
        })
    return {**votes_data(search_id, insight.votes, insight.chosen), "worlds": worlds}


# Registered once, when the module is imported.
_TABLE = st.components.v2.component(
    "chkobba_table",
    html='<div class="game"></div>',
    css=CARD_BACK_CSS + (FRONTEND_DIR / "table.css").read_text(encoding="utf-8"),
    js=(FRONTEND_DIR / "table.js").read_text(encoding="utf-8"),
)


_VOTES = st.components.v2.component(
    "chkobba_votes",
    html='<div class="search"></div>',
    css=(FRONTEND_DIR / "votes.css").read_text(encoding="utf-8"),
    js=(FRONTEND_DIR / "votes.js").read_text(encoding="utf-8"),
)


def show_votes(data: Data, key: str) -> None:
    """Bars that grow with the votes, after the imagined worlds if there are some."""
    publish_cards()
    _VOTES(data=data, key=key)


ScoreLine = tuple[str, str, tuple[str, str], tuple[int, int]]  # name, rule, counts, points


def score_html(lines: list[ScoreLine], names: tuple[str, str], label: str) -> str:
    """Score sheet of two players. A golden cell is worth its point."""
    rows = ""
    for name, rule, counts, points in lines:
        cells = "".join(f'<td class="{"won" if point else ""}">{count}</td>'
                        for count, point in zip(counts, points))
        note = f"<small>{rule}</small>" if rule else ""
        rows += f"<tr><th>{name}{note}</th>{cells}</tr>"
    totals = "".join(f"<td>{sum(line[3][player] for line in lines)}</td>" for player in (0, 1))
    heads = "".join(f"<th>{name}</th>" for name in names)
    return (f'<table class="royale scores"><thead><tr><th></th>{heads}</tr></thead>'
            f"<tbody>{rows}</tbody><tfoot><tr><th>{label}</th>{totals}</tr></tfoot></table>")


def points_table(summary: RoundSummary, name0: str, name1: str) -> None:
    """Every point of a finished round, for the two players."""
    lines = [(line.name, line.rule, line.counts, line.points) for line in summary.lines]
    st.html(score_html(lines, (name0, name1), "Points"))


def game_table(data: Data, key: str, on_played: Callable[[], None] = lambda: None) -> None:
    """Show the table. After a click, `on_played` runs and `played_move(key)` gives the move."""
    publish_cards()
    _TABLE(data=data, key=key, on_played_change=on_played)


def played_move(key: str) -> tuple[int, int] | None:
    """Index of the move clicked among the legal moves, and number of the move on screen.

    The browser could send anything, so the types are checked here and the rest by the caller.
    """
    played = st.session_state[key].get("played")
    if not isinstance(played, dict):
        return None
    index, number = played.get("move"), played.get("number")
    if type(index) is not int or type(number) is not int:
        return None
    return index, number


def wait_since(start: float, seconds: float) -> None:
    """Wait until `seconds` have passed since `start`, to let an animation finish."""
    time.sleep(max(0.0, start + seconds - time.perf_counter()))


def card_image(card: Card) -> str:
    """HTML image of a card, for a page that arranges the cards itself."""
    publish_cards()
    return f'<img src="{CARDS_URL}/{card_filename(card)}" alt="{card_label(card)}">'


def portrait(name: str, size: str = "") -> str:
    """A picture of the way an agent plays, made with the cards of the game."""
    images = {
        "random": [Card(4, "T"), Card(9, "C"), Card(2, "P")],
        "greedy": [Card(7, "D")],
        "ismcts": [None] * 3,  # it has to imagine the hidden cards
        "learned": [Card(rank, "C") for rank in (1, 3, 5, 7)],
        "omniscient": [Card(9, "C"), Card(10, "P"), Card(8, "D")],  # the same fan, face up
    }
    cards = "".join('<div class="card-back"></div>' if card is None else card_image(card)
                    for card in images[name])
    return f'<div class="royale portrait {name} {size}">{cards}</div>'


def show_cards(cards: list[Card | None], width: int = 74) -> None:
    """A row of cards that cannot be clicked; None is a hidden card."""
    publish_cards()
    images = ""
    for card in cards:
        style = f"display:block;width:{width}px;border-radius:5px"
        if card is None:
            image = f'<div class="card-back" role="img" aria-label="hidden card" style="{style}">'
            image += "</div>"
        else:
            image = f'<img src="{CARDS_URL}/{card_filename(card)}" alt="{card_label(card)}" '
            image += f'style="{style}">'
        images += image
    if None in cards:
        images += f"<style>{CARD_BACK_CSS}</style>"
    st.html(f'<div style="display:flex;flex-wrap:wrap;gap:12px;padding:5px">{images}</div>')
