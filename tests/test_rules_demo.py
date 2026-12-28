"""Tests of the replay of the Rules page: what its texts say must really happen."""

from game import Card, new_deck
from rules_demo import STEPS, demo_state, score_rows


def test_every_position_has_the_40_cards() -> None:
    for step in range(len(STEPS) + 1):
        state = demo_state(step)
        cards = [*state.hands[0], *state.hands[1], *state.table, *state.piles[0], *state.piles[1]]
        assert sorted(cards) == sorted(new_deck())
        assert state.is_terminal() == (step == len(STEPS))


def test_every_move_is_the_only_one_with_its_card() -> None:
    """The texts say what each card does: there must be no other choice for it."""
    for step, (move, _) in enumerate(STEPS):
        legal_moves = demo_state(step).legal_moves()
        assert [m for m in legal_moves if m.card == move.card] == [move]


def test_the_texts_are_true() -> None:
    assert Card(7, "D") in demo_state(1).piles[0]
    before, after = demo_state(2), demo_state(3)
    assert before.chkobbas == [0, 1]
    assert after.chkobbas == [1, 1]
    assert not after.table
    assert demo_state(5).table == [Card(8, "P"), Card(2, "D")]
    end = demo_state(6)
    assert Card(2, "D") in end.piles[1]
    assert len(end.piles[1]) == 21
    assert end.scores() == (4, 2)


def test_points_are_shown_when_they_are_certain() -> None:
    assert [row.points for row in score_rows(demo_state(3))] == [(0, 0)] * 4 + [(1, 1)]
    rows = score_rows(demo_state(6))
    assert [row.points for row in rows] == [(0, 1), (1, 0), (1, 0), (1, 0), (1, 1)]
    assert [row.counts for row in rows][:2] == [("19", "21"), ("6", "4")]
