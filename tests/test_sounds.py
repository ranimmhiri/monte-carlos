"""Tests of the sounds: the files exist, and each ending has the right one."""

import pytest

import match_service as service
from agent_lab import create_duel, play_next
from game import Rules
from match_service import AI, HUMAN
from sound_component import SOUNDS, SOUNDS_DIR
from table_component import duel_data, match_data
from value import ValueFunction


def test_every_sound_has_a_file_and_a_source() -> None:
    sources = (SOUNDS_DIR / "SOURCES.md").read_text(encoding="utf-8")
    for filename in SOUNDS.values():
        assert (SOUNDS_DIR / filename).is_file()
        assert f"`{filename}`" in sources


@pytest.mark.parametrize("seed", range(6))
def test_end_of_a_match_has_the_sound_of_its_winner(seed: int) -> None:
    match = service.create_match("greedy", f"test:{seed}", 100, Rules(target_score=1))
    while not (shown := service.view(match)).round_over:
        assert match_data(shown, "1", "Greedy", None)["ending"] is None
        if shown.legal_moves:
            service.play_human(match, shown.legal_moves[0], len(shown.obs.history))
        else:
            service.play_ai(match)
    expected = {HUMAN: "winner", AI: "loser", None: None}[shown.winner]
    assert match_data(shown, "1", "Greedy", None)["ending"] == expected


@pytest.mark.parametrize("seed", range(6))
def test_a_duel_only_has_a_winner_sound(seed: int) -> None:
    duel = create_duel("random", "greedy", f"test:{seed}", 100, first_player=0)
    value = ValueFunction.load()
    while not duel.state.is_terminal():
        assert duel_data(duel, "1")["ending"] is duel_data(duel, "1")["result"] is None
        play_next(duel, value)
    mine, theirs = duel.state.scores()
    data = duel_data(duel, "1")
    assert data["ending"] == (None if mine == theirs else "winner")
    if mine == theirs:
        assert data["result"] == {"text": "It is a draw", "trophy": None}
    else:
        assert data["result"]["text"] == ("Random wins!" if mine > theirs else "Greedy wins!")
        assert data["result"]["trophy"]
