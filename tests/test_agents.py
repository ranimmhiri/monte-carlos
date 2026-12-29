"""Tests of the baseline agents and of how rounds and matches are played."""

import os
import random
import subprocess
import sys
from pathlib import Path

import pytest

from agents import Agent, GreedyAgent, RandomAgent, greedy_key, play_match, play_round
from game import Card, ChkobbaState, Move, Obs, Rules, match_winner

ROOT = Path(__file__).resolve().parent.parent


def cards(text: str) -> list[Card]:
    """cards("7D 10C") -> [Card(7, "D"), Card(10, "C")]"""
    return [Card(int(word[:-1]), word[-1]) for word in text.split()]


def move(card: str, capture: str = "") -> Move:
    return Move(cards(card)[0], frozenset(cards(capture)))


def greedy_choices(
    hand: str, table: str, opponent: str = "10T", forced_capture: bool = True
) -> set[Move]:
    """All the moves the greedy agent can choose, depending on the random draw."""
    rules = Rules(forced_capture=forced_capture)
    state = ChkobbaState([cards(hand), cards(opponent)], cards(table), [], 0, rules)
    obs, moves = state.observation(0), state.legal_moves()
    return {GreedyAgent().choose(obs, moves, random.Random(seed)) for seed in range(50)}


# --- Agents ---


def test_random_agent_can_play_every_legal_move() -> None:
    state = ChkobbaState([cards("5D 9D 10D"), cards("1T")], cards("2D 3C 5P 7T"), [])
    obs, moves = state.observation(0), state.legal_moves()
    chosen = {RandomAgent().choose(obs, moves, random.Random(seed)) for seed in range(100)}
    assert chosen == set(moves)


def test_greedy_prefers_chkobba_to_haya() -> None:
    # The 10 empties the table; the 7 of diamonds would take the 7 of hearts.
    assert greedy_choices("7D 10P", "7C 3P") == {move("10P", "7C 3P")}


def test_chkobba_does_not_count_on_last_move() -> None:
    capture = move("7P", "7C")
    last = ChkobbaState([cards("7P"), []], cards("7C"), []).observation(0)
    before_last = ChkobbaState([cards("7P"), cards("1D")], cards("7C"), []).observation(0)
    end_of_deal = ChkobbaState([cards("7P"), []], cards("7C"), cards("1D")).observation(0)
    assert greedy_key(last, capture) == (False, False, 0, 2)
    assert greedy_key(before_last, capture) == (True, False, 0, 2)
    assert greedy_key(end_of_deal, capture) == (True, False, 0, 2)


def test_greedy_prefers_haya_to_diamonds() -> None:
    assert greedy_choices("7C 6D", "7D 1D 5D 10P") == {move("7C", "7D")}


def test_haya_counts_when_it_is_the_played_card() -> None:
    assert greedy_choices("7D 6D", "7C 1D 5D 10P") == {move("7D", "7C")}


def test_greedy_prefers_diamonds_to_cards() -> None:
    assert greedy_choices("2D 9P", "2C 1P 3P 5P") == {move("2D", "2C")}


def test_greedy_prefers_more_cards() -> None:
    assert greedy_choices("9P 5C", "1P 3P 5P 10C") == {move("9P", "1P 3P 5P")}


def test_placing_a_diamond_wins_nothing() -> None:
    assert greedy_choices("4D 5P", "5C 9C") == {move("5P", "5C")}


def test_greedy_captures_even_when_placing_is_allowed() -> None:
    assert greedy_choices("5P", "5C 9C", forced_capture=False) == {move("5P", "5C")}


def test_greedy_breaks_ties_at_random() -> None:
    assert greedy_choices("5P", "5C 5T") == {move("5P", "5C"), move("5P", "5T")}


# --- Rounds ---


class SpyAgent(RandomAgent):
    """Plays at random, records what it receives and can waste randomness."""

    def __init__(self, wasted: int = 0) -> None:
        self.wasted = wasted
        self.seen: list[Obs] = []

    def choose(self, obs: Obs, legal_moves: list[Move], rng: random.Random) -> Move:
        self.seen.append(obs)
        for _ in range(self.wasted):
            rng.random()
        return super().choose(obs, legal_moves, rng)


class CheatingAgent(Agent):
    """Plays a card it does not have."""

    def choose(self, obs: Obs, legal_moves: list[Move], rng: random.Random) -> Move:
        return Move(Card(99, "D"))


@pytest.mark.parametrize("first_player", [0, 1])
def test_each_agent_only_gets_its_own_observation(first_player: int) -> None:
    spies = (SpyAgent(), SpyAgent())
    play_round(*spies, seed=1, first_player=first_player)
    for player, spy in enumerate(spies):
        assert len(spy.seen) == 18
        assert all(type(obs) is Obs for obs in spy.seen)
        assert all(obs.player == obs.current_player == player for obs in spy.seen)
    assert spies[first_player].seen[0].history == ()


@pytest.mark.parametrize("first_player", [0, 1])
def test_same_seed_gives_same_round(first_player: int) -> None:
    rounds = [play_round(GreedyAgent(), RandomAgent(), 7, first_player) for _ in range(2)]
    assert rounds[0].is_terminal()
    assert rounds[0] == rounds[1]
    assert rounds[0] != play_round(GreedyAgent(), RandomAgent(), 8, first_player)


def dealt_hands(final: ChkobbaState) -> list[list[Card]]:
    """Hand received at each deal: the 3 cards each player plays in 6 moves."""
    played = [m.card for m in final.history]
    return [sorted(played[i + j: i + 6: 2]) for i in range(0, 36, 6) for j in (0, 1)]


def test_randomness_used_by_an_agent_does_not_change_the_cards() -> None:
    normal = play_round(SpyAgent(), RandomAgent(), 3, 0)
    wasteful = play_round(SpyAgent(wasted=5), RandomAgent(), 3, 0)
    assert normal.history != wasteful.history
    assert dealt_hands(normal) == dealt_hands(wasteful)


def test_illegal_choice_is_rejected() -> None:
    with pytest.raises(ValueError):
        play_round(CheatingAgent(), RandomAgent(), 1, 0)


PRINT_ROUNDS = """
from agents import GreedyAgent, RandomAgent, play_round
for seed in range(20):
    final = play_round(GreedyAgent(), RandomAgent(), seed, seed % 2)
    print([(m.card, sorted(m.capture)) for m in final.history], final.scores())
"""


def test_rounds_do_not_depend_on_hash_seed() -> None:
    outputs = [
        subprocess.run(
            [sys.executable, "-c", PRINT_ROUNDS],
            cwd=ROOT / "src",
            env={**os.environ, "PYTHONHASHSEED": hash_seed},
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        for hash_seed in ("1", "2")
    ]
    assert outputs[0]
    assert outputs[0] == outputs[1]


# --- Matches ---


@pytest.mark.parametrize(
    "totals, winner",
    [((10, 3), None), ((11, 3), 0), ((3, 11), 1), ((11, 11), None), ((12, 13), 1), ((0, 0), None)],
)
def test_match_winner(totals: tuple[int, int], winner: int | None) -> None:
    assert match_winner(totals, Rules()) == winner


@pytest.mark.parametrize("target_score", [1, 11])
def test_match_never_ends_level(target_score: int) -> None:
    # With a target of 1 point, ties that need another round are frequent.
    rules = Rules(target_score=target_score)
    for seed in range(50):
        totals = play_match(RandomAgent(), RandomAgent(), seed, rules)
        assert totals[0] != totals[1]
        assert max(totals) >= target_score


def test_match_alternates_first_player_and_adds_rounds() -> None:
    spies = (SpyAgent(), SpyAgent())
    totals = play_match(*spies, seed=1)
    starts = [[obs for obs in spy.seen if not obs.history] for spy in spies]
    n_rounds = len(spies[0].seen) // 18
    assert n_rounds > 1
    assert [len(s) for s in starts] == [(n_rounds + 1) // 2, n_rounds // 2]
    scores = [
        play_round(RandomAgent(), RandomAgent(), f"1:{i}", i % 2).scores() for i in range(n_rounds)
    ]
    assert totals == (sum(s[0] for s in scores), sum(s[1] for s in scores))


def test_same_seed_gives_same_match() -> None:
    matches = [play_match(GreedyAgent(), RandomAgent(), seed=4) for _ in range(2)]
    assert matches[0] == matches[1]


# --- Playing strength ---


@pytest.mark.slow
def test_greedy_beats_random() -> None:
    rewards = [
        play_round(GreedyAgent(), RandomAgent(), seed, seed % 2).reward(0) for seed in range(200)
    ]
    assert rewards.count(1.0) > rewards.count(0.0)
