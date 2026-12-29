"""Tests of the Streamlit app, without a browser."""

from collections.abc import Iterator
from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import match_service as service
import table_component
from game import Card, Move, Rules
from match_service import AI
from table_component import card_label, describe_move, match_data, played_move

APP = str(Path(__file__).resolve().parent.parent / "app.py")


@pytest.fixture
def app(monkeypatch: pytest.MonkeyPatch) -> AppTest:
    monkeypatch.setattr(table_component, "wait_since", lambda start, seconds: None)
    at = AppTest.from_file(APP, default_timeout=20).run()
    assert not at.exception
    return at


def card_ids(value: object) -> Iterator[str]:
    """Identifier of every card found in the data sent to the browser."""
    if isinstance(value, dict):
        if "id" in value:
            yield value["id"]
        for item in value.values():
            yield from card_ids(item)
    elif isinstance(value, list):
        for item in value:
            yield from card_ids(item)


def play_round_in_app(at: AppTest) -> None:
    """Play the human's moves; the page plays the AI's."""
    while not service.view(at.session_state["match"]).round_over:
        match = at.session_state["match"]
        shown = service.view(match)
        assert shown.legal_moves
        service.play_human(match, shown.legal_moves[0], len(shown.obs.history))
        at.run()
        assert not at.exception


def test_texts() -> None:
    move = Move(Card(10, "P"), frozenset({Card(7, "T"), Card(3, "C")}))
    assert describe_move(move) == "K♠ takes 3♥ + 7♣"
    assert card_label(Card(8, "D")) == "Q♦"
    assert "placed" in describe_move(Move(Card(1, "D")))


def test_browser_never_receives_a_hidden_card() -> None:
    match = service.create_match("greedy", "secret")
    while not match.state.is_terminal():
        shown = service.view(match)
        data = match_data(shown, "1", "Greedy", None)
        hidden = {f"{c.rank}{c.suit}" for c in [*match.state.hands[AI], *match.state.deck]}
        assert hidden.isdisjoint(card_ids(data))
        assert "secret" not in str(data)
        assert data["opponent"]["cards"] == len(match.state.hands[AI])
        assert len(data["moves"]) == len(shown.legal_moves)
        if shown.legal_moves:
            service.play_human(match, shown.legal_moves[0], len(shown.obs.history))
        else:
            service.play_ai(match)


@pytest.mark.parametrize(
    "value, expected",
    [
        ({"move": 1, "number": 4}, (1, 4)),
        (None, None),
        ("x", None),
        ({"move": 1}, None),
        ({"move": "1", "number": 4}, None),
        ({"move": True, "number": 4}, None),
    ],
)
def test_clicks_are_checked(
    value: object, expected: tuple[int, int] | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(st, "session_state", {"table": {"played": value}})
    assert played_move("table") == expected


def test_rules_page_can_change_cards(app: AppTest) -> None:
    first = app.session_state["rules_state"]
    assert first.hands[0] == [Card(5, "D"), Card(9, "C"), Card(10, "P")]
    app.button(key="rules_other").click().run()
    assert not app.exception
    assert app.session_state["rules_state"] != first


def test_rules_page_replays_the_end_of_a_round(app: AppTest) -> None:
    assert app.title[0].value == "Chkobba :yellow[Royale]"
    for _ in range(6):
        app.button(key="rules_next").click().run()
        assert not app.exception
    assert "You win this round" in " ".join(m.value for m in app.markdown)
    app.button(key="rules_again").click().run()
    assert app.button(key="rules_next").label == "Play the first card"
    assert not app.exception


def score_sheets(app: AppTest) -> list[str]:
    """The score sheets on the page."""
    return [e.proto.body for e in app.get("html") if 'class="royale scores"' in e.proto.body]


@pytest.mark.parametrize("opponent", service.OPPONENTS)
def test_a_round_can_be_played_against_each_opponent(app: AppTest, opponent: str) -> None:
    app.switch_page("src/app_pages/play.py").run()
    app.select_slider(key="play_simulations").set_value(100)
    app.button(key=f"start_{opponent}").click().run()
    assert app.session_state["match"].n_simulations == 100
    play_round_in_app(app)
    assert len(score_sheets(app)) == 1
    next(b for b in app.button if b.label == "Next round").click().run()
    assert not app.exception
    # The AI starts the second round: the page has already played its first move.
    shown = service.view(app.session_state["match"])
    assert (shown.round_number, len(shown.obs.history)) == (2, 1)


def test_hint_and_new_match(app: AppTest) -> None:
    app.switch_page("src/app_pages/play.py").run()
    app.button(key="start_random").click().run()
    next(b for b in app.button if b.label == "Give me a hint").click().run()
    assert not app.exception
    assert app.session_state["hint"] in service.view(app.session_state["match"]).legal_moves
    next(b for b in app.button if b.label == "New match").click().run()
    assert app.session_state["match"] is None
    assert not app.exception


def test_end_of_a_match_and_play_again(app: AppTest) -> None:
    match = service.create_match("greedy", "test:end", 100, Rules(target_score=1))
    app.session_state["match"] = match
    app.session_state["match_count"] = 1
    app.session_state["hint"] = None
    app.switch_page("src/app_pages/play.py").run()
    while service.view(match).winner is None:
        play_round_in_app(app)
        if service.view(match).winner is None:
            next(b for b in app.button if b.label == "Next round").click().run()
    assert not app.exception
    assert any("the match, " in e.proto.body for e in app.get("html"))
    next(b for b in app.button if b.label == "Play again").click().run()
    assert app.session_state["match"].opponent == "greedy"
    assert service.view(app.session_state["match"]).totals == (0, 0)
    assert not app.exception


def finished_match(winner: int) -> service.Match:
    """A match of one round, won by the player asked for."""
    for number in range(200):
        match = service.create_match("greedy", f"test:{number}", 100, Rules(target_score=1))
        while not match.state.is_terminal():
            shown = service.view(match)
            if shown.legal_moves:
                service.play_human(match, shown.legal_moves[0], len(shown.obs.history))
            else:
                service.play_ai(match)
        if service.view(match).winner == winner:
            return match
    raise AssertionError("no such match")


@pytest.mark.parametrize("winner, words", [
    (service.HUMAN, ("Royal Flush? Nah.", "Royal Chkobba!", "The crown is yours.", "You win")),
    (AI, ("Better luck next shuffle,", "Your Majesty.", "Greedy wins")),
])
def test_finale(app: AppTest, winner: int, words: tuple[str, ...]) -> None:
    app.session_state["match"] = finished_match(winner)
    app.session_state["match_count"] = 1
    app.session_state["hint"] = None
    app.switch_page("src/app_pages/play.py").run()
    assert not app.exception
    finale = next(e.proto.body for e in app.get("html") if "finale" in e.proto.body)
    for text in words:
        assert text in finale


def test_analysis_after_a_round(app: AppTest) -> None:
    app.switch_page("src/app_pages/play.py").run()
    app.select_slider(key="play_simulations").set_value(100)
    app.button(key="start_learned").click().run()
    assert not app.selectbox  # nothing about the AI's moves during the round
    play_round_in_app(app)
    moves = app.selectbox[0]
    assert len(moves.options) == 18
    moves.select_index(3).run()
    assert not app.exception


def test_mind_page(app: AppTest) -> None:
    app.switch_page("src/app_pages/mind.py").run()
    assert not app.exception
    app.button(key="mind_next").click().run()
    app.segmented_control(key="mind_agent").set_value("learned").run()
    app.segmented_control(key="mind_simulations").set_value(100).run()
    app.selectbox(key="mind_world").select_index(9).run()
    assert "really held" not in " ".join(m.value for m in app.markdown)
    app.toggle(key="mind_truth").set_value(True).run()
    assert "really held" in " ".join(m.value for m in app.markdown)
    assert not app.exception


def test_duel_page(app: AppTest) -> None:
    app.switch_page("src/app_pages/duel.py").run()
    app.select_slider(key="duel_simulations").set_value(100).run()
    app.selectbox(key="duel_top").set_value("greedy").run()
    duel = app.session_state["duel"]
    assert (duel.names, duel.n_simulations) == (("ismcts", "greedy"), 100)
    app.button(key="duel_next").click().run()
    assert len(app.session_state["duel"].state.history) == 1
    app.button(key="duel_end").click().run()
    assert app.session_state["duel"].state.is_terminal()
    assert len(score_sheets(app)) == 1
    app.button(key="duel_new").click().run()
    assert not app.session_state["duel"].state.history
    assert not app.exception


def test_duel_plays_automatically(app: AppTest) -> None:
    app.switch_page("src/app_pages/duel.py").run()
    app.selectbox(key="duel_bottom").set_value("random").run()
    app.selectbox(key="duel_top").set_value("greedy").run()
    app.toggle(key="duel_auto").set_value(True).run()
    assert app.session_state["duel"].state.is_terminal()
    assert not app.exception


def test_results_page(app: AppTest) -> None:
    app.switch_page("src/app_pages/results.py").run()
    assert not app.exception
    assert app.title[0].value == "Hidden cards cost 23 points"
    text = " ".join(m.value for m in app.markdown)
    for number in ("wins 84%", "wins 61%", "174 won, 51 drawn, 175 lost", "2.7 times faster"):
        assert number in text


def test_opponent_descriptions_come_from_the_results(app: AppTest) -> None:
    app.switch_page("src/app_pages/play.py").run()
    text = " ".join(e.proto.body for e in app.get("html"))
    assert "Wins 63% of its rounds against Random" in text
    assert "Wins 61% of its rounds against Greedy" in text
    assert "20,000 rounds" in text


def test_every_card_image_is_served(app: AppTest) -> None:
    assert len(list(table_component.STATIC_CARDS_DIR.glob("*_*.svg"))) == 40
