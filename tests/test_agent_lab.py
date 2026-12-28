"""Tests of the searches in detail and of the duels."""

import random
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor

import pytest

from agent_lab import (
    NAMES,
    Branch,
    build_agent,
    create_duel,
    example_position,
    explain_move,
    play_next,
)
from agents import play_round
from game import unseen_cards
from value import ValueFunction


@pytest.fixture(scope="module")
def value() -> ValueFunction:
    return ValueFunction.load()


def branches(branch: Branch) -> Iterator[Branch]:
    yield branch
    for child in branch.children:
        yield from branches(child)


@pytest.mark.parametrize("number", range(12))
def test_example_positions(number: int) -> None:
    state = example_position(number)
    assert state == example_position(number)
    assert state.current_player == 0
    assert len(state.legal_moves()) >= 3


@pytest.mark.parametrize("name", ["ismcts", "learned"])
@pytest.mark.parametrize("n_simulations", [100, 105])
def test_votes_add_up_and_the_move_is_the_agent_s(name: str, n_simulations: int) -> None:
    state = example_position(1)
    insight = explain_move(state, name, n_simulations, "x")
    assert sum(vote.visits for vote in insight.votes) == n_simulations
    assert len(insight.worlds) == 10
    for vote in insight.votes:
        by_world = [v.visits for world in insight.worlds for v in world.votes
                    if v.move == vote.move]
        assert sum(by_world) == vote.visits
    # The agent alone, with the same generator, plays the move shown.
    chosen = build_agent(name, n_simulations).choose(
        state.observation(0), state.legal_moves(), random.Random("x:p0")
    )
    assert insight.chosen == chosen
    assert insight.chosen == insight.votes[0].move
    assert state == example_position(1)  # the search did not change the position


def test_worlds_are_possible() -> None:
    state = example_position(2)
    insight = explain_move(state, "ismcts", 100, "x")
    unseen = set(unseen_cards(insight.obs))
    assert insight.real_hand == tuple(sorted(state.hands[1]))
    for world in insight.worlds:
        assert len(world.opponent_hand) == len(state.hands[1])
        assert unseen.issuperset(world.opponent_hand)
        assert world.tree.visits == sum(vote.visits for vote in world.votes)
        for branch in branches(world.tree):
            assert 0 <= branch.mean_reward <= 1
            assert sum(child.visits for child in branch.children) <= branch.visits


def test_only_imagining_agents_can_be_explained() -> None:
    with pytest.raises(ValueError):
        explain_move(example_position(0), "omniscient", 10, "x")


@pytest.mark.parametrize("names", [("ismcts", "omniscient"), ("learned", "greedy"),
                                   ("random", "ismcts")])
def test_duel_is_the_same_round_as_play_round(names: tuple[str, str], value: ValueFunction) -> None:
    duel = create_duel(*names, "7", n_simulations=30, first_player=1)
    while not duel.state.is_terminal():
        legal_moves = duel.state.legal_moves()
        name = duel.names[duel.state.current_player]
        move = play_next(duel, value)
        votes = duel.votes[-1]
        if name in ("random", "greedy") or len(legal_moves) == 1:
            assert votes == ()
        else:
            assert sum(vote.visits for vote in votes) == 30
            assert votes[0].visits == next(v.visits for v in votes if v.move == move)
    expected = play_round(*(build_agent(name, 30) for name in names), "7", first_player=1)
    assert duel.state == expected
    assert len(duel.estimates) == 37
    assert duel.estimates[-1] == expected.reward(0)
    with pytest.raises(ValueError):
        play_next(duel, value)


def test_every_agent_has_a_name() -> None:
    for name in NAMES:
        build_agent(name, 10)


def test_simultaneous_requests_play_one_card(value: ValueFunction) -> None:
    """A page may ask twice at the same time: the round must be the same as with one request."""
    duel = create_duel("ismcts", "greedy", "test:together", 60)
    alone = create_duel("ismcts", "greedy", "test:together", 60)
    with ThreadPoolExecutor(4) as pool:
        for number in range(36):
            moves = list(pool.map(lambda _: play_next(duel, value, number), range(4)))
            assert len([move for move in moves if move is not None]) == 1
            play_next(alone, value)
    assert duel.state == alone.state
    assert duel.estimates == alone.estimates
