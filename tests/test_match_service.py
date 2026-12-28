"""Tests of the match service used by the interfaces."""

import random
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import fields, is_dataclass

import pytest

from agents import GreedyAgent, play_match, play_round
from game import Card, Move, Rules
from match_service import (
    AI,
    HUMAN,
    OPPONENTS,
    Match,
    MatchError,
    analyse,
    build_opponent,
    create_match,
    hint,
    next_round,
    play_ai,
    play_human,
    round_summary,
    view,
)


def human_rng(match: Match) -> random.Random:
    """The generator that `play_round` gives to player 0."""
    return random.Random(f"{match.seed}:{match.round_index}:p0")


def play_one_move(match: Match, rng: random.Random) -> None:
    """One move by whoever must play; a greedy agent stands in for the human."""
    shown = view(match)
    if shown.legal_moves:
        move = GreedyAgent().choose(shown.obs, list(shown.legal_moves), rng)
        play_human(match, move, len(shown.obs.history))
    else:
        play_ai(match)


def finish_round(match: Match) -> None:
    rng = human_rng(match)
    while not view(match).round_over:
        play_one_move(match, rng)


def cards_in(value: object) -> Iterator[Card]:
    """Every card found anywhere inside `value`."""
    if isinstance(value, Card):
        yield value
    elif is_dataclass(value):
        for item in fields(value):
            yield from cards_in(getattr(value, item.name))
    elif isinstance(value, (list, tuple, set, frozenset)):
        for item in value:
            yield from cards_in(item)


# --- Course of the match ---


@pytest.mark.parametrize("opponent", OPPONENTS)
def test_same_match_as_play_match(opponent: str) -> None:
    match = create_match(opponent, "test", 20)
    finish_round(match)
    while view(match).winner is None:
        next_round(match)
        finish_round(match)
    agents = GreedyAgent(), build_opponent(opponent, 20)
    assert match.totals == play_match(*agents, "test")
    index = match.round_index
    assert index > 0
    assert match.state == play_round(*agents, f"test:{index}", index % 2)
    assert view(match).winner == (0 if match.totals[0] > match.totals[1] else 1)
    with pytest.raises(MatchError):
        next_round(match)


def test_first_player_alternates() -> None:
    match = create_match("random", 1)
    assert view(match).legal_moves
    finish_round(match)
    next_round(match)
    assert view(match).round_number == 2
    assert not view(match).legal_moves


def test_refused_moves_change_nothing() -> None:
    match = create_match("greedy", 3)
    shown = view(match)
    with pytest.raises(MatchError):
        play_human(match, Move(match.state.hands[AI][0]), 0)
    with pytest.raises(MatchError):
        play_ai(match)
    with pytest.raises(MatchError):
        next_round(match)
    assert view(match) == shown
    play_human(match, shown.legal_moves[0], 0)
    after = view(match)
    play_ai(match)
    with pytest.raises(MatchError):  # double click
        play_human(match, view(match).legal_moves[0], 0)
    assert len(view(match).obs.history) == len(after.obs.history) + 1


@pytest.mark.parametrize("opponent, n_simulations", [("omniscient", 10), ("x", 10), ("ismcts", 0),
                                                     ("ismcts", 10**6)])
def test_impossible_matches_are_refused(opponent: str, n_simulations: int) -> None:
    with pytest.raises(MatchError):
        create_match(opponent, 1, n_simulations)


# --- Hidden information ---


def test_view_never_contains_a_hidden_card_or_the_seed() -> None:
    for seed in range(10):
        match = create_match("greedy", f"secret-{seed}")
        rng = human_rng(match)
        while not view(match).round_over:
            shown = view(match)
            hidden = {*match.state.hands[AI], *match.state.deck}
            assert len(hidden) == shown.obs.opponent_hand_size + shown.obs.deck_size
            assert hidden.isdisjoint(cards_in(shown))
            assert shown.seed is None
            assert "secret" not in repr(shown) + repr(match)
            assert "Card" not in repr(match)
            play_one_move(match, rng)


def test_view_does_not_depend_on_hidden_cards() -> None:
    """Counting cards is not enough: nothing else may change with the hidden cards."""
    match = create_match("greedy", 5)
    rng, shuffler = human_rng(match), random.Random(0)
    different = 0
    while not view(match).round_over:
        shown, state = view(match), match.state
        match.state = state.clone()
        hidden = match.state.hands[AI] + match.state.deck
        shuffler.shuffle(hidden)
        size = len(state.hands[AI])
        match.state.hands[AI], match.state.deck = hidden[:size], hidden[size:]
        different += match.state != state
        assert view(match) == shown
        if shown.legal_moves:
            other_hint = hint(match, 20)
            match.state = state
            assert hint(match, 20) == other_hint
        match.state = state
        play_one_move(match, rng)
    assert different > 25


def test_errors_do_not_tell_what_the_ai_holds() -> None:
    match = create_match("greedy", 7)
    play_human(match, view(match).legal_moves[0], 0)
    held, not_held = match.state.hands[AI][0], match.state.deck[0]
    messages = []
    for card in (held, not_held):
        with pytest.raises(MatchError) as error:
            play_human(match, Move(card), 1)
        messages.append(str(error.value))
    assert messages[0] == messages[1]


def test_nothing_is_explained_before_the_end_of_the_round() -> None:
    match = create_match("ismcts", 2, 10)
    play_human(match, view(match).legal_moves[0], 0)
    play_ai(match)
    with pytest.raises(MatchError):
        analyse(match, 1)
    with pytest.raises(MatchError):
        round_summary(match)


def test_seed_is_shown_once_the_match_is_over() -> None:
    match = create_match("random", "s", rules=Rules(target_score=1))
    finish_round(match)
    while view(match).winner is None:
        assert view(match).seed is None
        next_round(match)
        finish_round(match)
    assert view(match).seed == "s"


# --- Hints ---


def test_hints_are_legal_and_do_not_change_the_ai() -> None:
    plain, helped = create_match("ismcts", 4, 20), create_match("ismcts", 4, 20)
    finish_round(plain)
    rng = human_rng(helped)
    while not view(helped).round_over:
        if view(helped).legal_moves:
            assert hint(helped, 20) in view(helped).legal_moves
        play_one_move(helped, rng)
    assert helped.state == plain.state


# --- After the round ---


def test_summary_explains_the_score() -> None:
    owners = set()
    for seed in range(30):
        match = create_match("greedy", seed)
        finish_round(match)
        summary = round_summary(match)
        for player in (HUMAN, AI):
            points = sum(line.points[player] for line in summary.lines)
            assert points == summary.scores[player] == match.totals[player]
        cards, diamonds, haya = (line.counts for line in summary.lines[:3])
        assert sum(map(int, cards)) == 40
        assert sum(map(int, diamonds)) == 10
        assert sorted(haya) == ["no", "yes"]
        owners.add(summary.leftovers_owner)
        # Every card was either captured by a move or left on the table.
        captures = [move for move in match.state.history if move.capture]
        assert len(summary.leftovers) + sum(1 + len(m.capture) for m in captures) == 40
    assert owners >= {HUMAN, AI}


@pytest.mark.parametrize("opponent", ["ismcts", "learned"])
def test_analysis_shows_the_search_that_chose_the_move(opponent: str) -> None:
    match = create_match(opponent, 6, 60)
    finish_round(match)
    searched = 0
    for index in range(1, 36, 2):  # the human started: the AI played every other move
        analysis = analyse(match, index)
        assert analysis.chosen == match.state.history[index]
        assert analysis.obs.player == AI
        assert len(analysis.human_hand) == analysis.obs.opponent_hand_size
        if analysis.votes:
            searched += 1
            assert sum(vote.visits for vote in analysis.votes) == 60
            best = max(vote.visits for vote in analysis.votes)
            assert analysis.chosen in [v.move for v in analysis.votes if v.visits == best]
            assert all(0 <= vote.mean_reward <= 1 for vote in analysis.votes)
    assert searched > 5
    with pytest.raises(MatchError):
        analyse(match, 0)


def test_analysis_without_search_has_no_votes() -> None:
    match = create_match("greedy", 6)
    finish_round(match)
    assert analyse(match, 1).votes == ()


def test_simultaneous_requests_play_the_ai_once() -> None:
    match = create_match("ismcts", "test:together", 60)
    alone = create_match("ismcts", "test:together", 60)

    def request(_: int) -> bool:
        try:
            play_ai(match)
        except MatchError:
            return False
        return True

    with ThreadPoolExecutor(4) as pool:
        while not match.state.is_terminal():
            shown = view(match)
            if shown.legal_moves:
                for each in (match, alone):
                    play_human(each, shown.legal_moves[0], len(shown.obs.history))
            else:
                assert sum(pool.map(request, range(4))) == 1
                play_ai(alone)
    assert match.state == alone.state
