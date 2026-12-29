"""Tests of the game rules."""

import copy
import os
import random
import subprocess
import sys
from collections import Counter
from collections.abc import Iterator
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from game import Card, ChkobbaState, Move, Rules, determinize, new_deck

ROOT = Path(__file__).resolve().parent.parent


def cards(text: str) -> list[Card]:
    """cards("7D 10C") -> [Card(7, "D"), Card(10, "C")]"""
    return [Card(int(word[:-1]), word[-1]) for word in text.split()]


def move(card: str, capture: str = "") -> Move:
    return Move(cards(card)[0], frozenset(cards(capture)))


def legal(hand: str, table: str, forced_capture: bool = True) -> list[Move]:
    rules = Rules(forced_capture=forced_capture)
    return ChkobbaState([cards(hand), []], cards(table), [], 0, rules).legal_moves()


def same_moves(actual: list[Move], expected: list[Move]) -> bool:
    """Same moves, without duplicates, in any order."""
    return len(actual) == len(expected) and set(actual) == set(expected)


# --- Cards and deal ---


def test_deck_has_40_unique_cards() -> None:
    deck = new_deck()
    assert len(deck) == len(set(deck)) == 40
    assert {c.rank for c in deck} == set(range(1, 11))
    assert {c.suit for c in deck} == set("DCPT")


def test_default_rules() -> None:
    assert Rules() == Rules(forced_capture=True, target_score=11)


@pytest.mark.parametrize(
    "value, attribute", [(Card(7, "D"), "rank"), (move("7D"), "card"), (Rules(), "target_score")]
)
def test_values_are_frozen(value: object, attribute: str) -> None:
    with pytest.raises(FrozenInstanceError):
        setattr(value, attribute, None)


def test_cards_are_ordered() -> None:
    assert sorted(cards("10C 2P 2D")) == cards("2D 2P 10C")


@pytest.mark.parametrize("first_player", [0, 1])
def test_new_deals_every_card_once(first_player: int) -> None:
    state = ChkobbaState.new(random.Random(1), first_player, Rules())
    assert [len(hand) for hand in state.hands] == [3, 3]
    assert len(state.table) == 4
    assert len(state.deck) == 30
    assert state.current_player == first_player
    dealt = state.hands[0] + state.hands[1] + state.table + state.deck
    assert sorted(dealt) == sorted(new_deck())


def test_deal_depends_only_on_seed() -> None:
    first = ChkobbaState.new(random.Random(1), 0, Rules())
    assert first == ChkobbaState.new(random.Random(1), 0, Rules())
    assert first != ChkobbaState.new(random.Random(2), 0, Rules())


# --- Legal moves ---


def test_reference_case() -> None:
    expected = [
        move("5D", "5P"),
        move("9D", "2D 7T"),
        move("10D", "3C 7T"),
        move("10D", "2D 3C 5P"),
    ]
    assert same_moves(legal("5D 9D 10D", "2D 3C 5P 7T"), expected)


def test_queen_is_8_and_jack_is_9() -> None:
    assert legal("8D", "2D 3C 5P 7T") == [move("8D", "3C 5P")]
    assert legal("9D", "2D 3C 5P 7T") == [move("9D", "2D 7T")]


def test_several_equal_cards_give_one_move_each() -> None:
    expected = [move("7D", "7C"), move("7D", "7P"), move("7D", "7T")]
    assert same_moves(legal("7D", "7C 7P 7T"), expected)


def test_equal_card_forbids_sums() -> None:
    assert legal("7D", "3C 4P 7T") == [move("7D", "7T")]


def test_several_sums() -> None:
    expected = [move("6D", "1C 5P"), move("6D", "2T 4D"), move("6D", "1C 2T 3P")]
    assert same_moves(legal("6D", "1C 5P 2T 4D 3P"), expected)


def test_sums_distinguish_suits() -> None:
    expected = [move("6D", "2C 4P"), move("6D", "2T 4P")]
    assert same_moves(legal("6D", "2C 2T 4P"), expected)


@pytest.mark.parametrize("table", ["", "3C 9P"])
def test_card_is_placed_without_capture(table: str) -> None:
    assert legal("4D", table) == [move("4D")]


def test_optional_capture_also_allows_placing() -> None:
    expected = [move("5D", "5P"), move("5D"), move("8D", "3C 5P"), move("8D"), move("1D")]
    assert same_moves(legal("5D 8D 1D", "3C 5P", forced_capture=False), expected)


def test_moves_come_from_current_player() -> None:
    state = ChkobbaState([cards("4D"), cards("6D")], [], [], current_player=1)
    assert state.legal_moves() == [move("6D")]


# Tables of 10 cards: many sums, so an unstable order would show.
PRINT_MOVES = """
import random
from game import ChkobbaState, Rules
for seed in range(50):
    for forced in (True, False):
        state = ChkobbaState.new(random.Random(seed), seed % 2, Rules(forced_capture=forced))
        print(state.hands, state.table)
        state.table += state._draw(6)
        for m in state.legal_moves():
            print(m.card, sorted(m.capture))
"""


# Whole rounds: the full state is printed after each move, along with one sample.
# Captures are sorted, because printing a frozenset has no fixed order.
PRINT_ROUNDS = """
import random
from game import ChkobbaState, determinize

def show(state):
    print(state.hands, state.table, state.deck, state.current_player, state.piles)
    print(state.chkobbas, state.last_capturer)
    print([(m.card, sorted(m.capture)) for m in state.history])

for seed in range(20):
    rng = random.Random(seed)
    state = ChkobbaState.new(rng, seed % 2)
    while not state.is_terminal():
        state.apply(rng.choice(state.legal_moves()))
        show(state)
        show(determinize(state.observation(0), rng))
"""


@pytest.mark.parametrize("script", [PRINT_MOVES, PRINT_ROUNDS])
def test_results_do_not_depend_on_hash_seed(script: str) -> None:
    outputs = [
        subprocess.run(
            [sys.executable, "-c", script],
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


# --- Playing a move ---


def position(
    hand0: str = "",
    hand1: str = "",
    table: str = "",
    deck: str = "",
    player: int = 0,
    last_capturer: int | None = None,
    forced_capture: bool = True,
) -> ChkobbaState:
    state = ChkobbaState([cards(hand0), cards(hand1)], cards(table), cards(deck), player)
    state.rules = Rules(forced_capture=forced_capture)
    state.last_capturer = last_capturer
    return state


def finished(pile0: str = "", pile1: str = "", chkobbas: tuple[int, int] = (0, 0)) -> ChkobbaState:
    state = ChkobbaState([[], []], [], [])
    state.piles = [cards(pile0), cards(pile1)]
    state.chkobbas = list(chkobbas)
    return state


def test_placing_puts_card_on_table() -> None:
    state = position("4D 1D", "2C", "9P")
    state.apply(move("4D"))
    assert state.table == cards("9P 4D")
    assert state.hands == [cards("1D"), cards("2C")]
    assert state.piles == [[], []]
    assert state.last_capturer is None
    assert state.current_player == 1


@pytest.mark.parametrize("player", [0, 1])
def test_capture_fills_pile(player: int) -> None:
    state = position("5D 1D", "5D 1D", "2C 3P 9T", player=player)
    state.apply(move("5D", "2C 3P"))
    assert state.table == cards("9T")
    assert sorted(state.piles[player]) == sorted(cards("5D 2C 3P"))
    assert state.piles[1 - player] == []
    assert state.last_capturer == player
    assert state.chkobbas == [0, 0]
    assert state.current_player == 1 - player


@pytest.mark.parametrize("player", [0, 1])
def test_chkobba_when_capture_empties_table(player: int) -> None:
    state = position("5D 1D", "5D 1D", "2C 3P", player=player)
    state.apply(move("5D", "2C 3P"))
    assert state.table == []
    assert state.chkobbas[player] == 1
    assert state.chkobbas[1 - player] == 0


def test_no_chkobba_on_last_move() -> None:
    state = position("5D", "", "5C")
    state.apply(move("5D", "5C"))
    assert state.is_terminal()
    assert state.chkobbas == [0, 0]
    assert len(state.piles[0]) == 2


def test_chkobba_counts_on_move_35() -> None:
    state = position("5D", "1D", "5C")
    state.apply(move("5D", "5C"))
    assert state.chkobbas == [1, 0]


def test_chkobba_counts_on_last_move_of_a_deal() -> None:
    state = position("5D", "", "5C", deck="1D 1C 1P 1T 2D 2C")
    state.apply(move("5D", "5C"))
    assert state.chkobbas == [1, 0]
    assert [len(hand) for hand in state.hands] == [3, 3]


def test_new_deal_when_both_hands_are_empty() -> None:
    state = position("4D", "", "9P", deck="1D 1C 1P 1T 2D 2C 3D")
    state.apply(move("4D"))
    assert [len(hand) for hand in state.hands] == [3, 3]
    assert state.table == cards("9P 4D")
    assert state.deck == cards("1D")
    assert state.current_player == 1


def test_no_new_deal_while_a_hand_remains() -> None:
    state = position("4D", "5D", "9P", deck="1D 1C 1P 1T 2D 2C")
    state.apply(move("4D"))
    assert state.hands == [[], cards("5D")]
    assert len(state.deck) == 6


@pytest.mark.parametrize("last_capturer", [0, 1])
def test_leftovers_go_to_last_capturer_without_chkobba(last_capturer: int) -> None:
    state = position("4D", "", "9P 10C", last_capturer=last_capturer)
    state.apply(move("4D"))
    assert sorted(state.piles[last_capturer]) == cards("4D 9P 10C")
    assert state.piles[1 - last_capturer] == []
    assert state.table == []
    assert state.chkobbas == [0, 0]


def test_leftovers_after_capture_on_last_move() -> None:
    state = position("4D", "", "4P 10C", last_capturer=1)
    state.apply(move("4D", "4P"))
    assert sorted(state.piles[0]) == cards("4D 4P 10C")
    assert state.piles[1] == []


def test_leftovers_stay_unscored_without_any_capture() -> None:
    state = position("7D", "", "7P", forced_capture=False)
    state.apply(move("7D"))
    assert state.is_terminal()
    assert state.table == cards("7P 7D")
    assert state.piles == [[], []]
    assert state.scores() == (0, 0)


@pytest.mark.parametrize(
    "illegal",
    [
        move("6C"),  # opponent's card
        move("5D"),  # placed although a capture is mandatory
        move("5D", "2C 3P"),  # sum although an equal card is present
        move("5D", "5P 2C"),  # equal card plus another one
        move("9D", "5P"),  # wrong sum
        move("9D", "4T 5T"),  # cards not on the table
    ],
)
def test_illegal_move_is_rejected_and_changes_nothing(illegal: Move) -> None:
    state = position("5D 9D", "6C", "2C 3P 5P")
    before = copy.deepcopy(state)
    with pytest.raises(ValueError):
        state.apply(illegal)
    assert state == before


def test_no_move_after_the_end() -> None:
    with pytest.raises(ValueError):
        finished().apply(move("5D"))


# --- Scoring ---

BLACK_CARDS = [Card(rank, suit) for suit in "PT" for rank in (1, 2, 3, 4, 5, 8, 9, 10)]
HEARTS = [Card(rank, "C") for rank in (1, 2, 3, 4, 5, 8, 9, 10)]


@pytest.mark.parametrize("size0, expected", [(20, (0, 0)), (21, (1, 0)), (19, (0, 1))])
def test_cards_point(size0: int, expected: tuple[int, int]) -> None:
    # Cards with no 6, 7 or diamond: only their number matters here.
    neutral = (BLACK_CARDS + HEARTS) * 2
    state = finished()
    state.piles = [neutral[:size0], neutral[: 40 - size0]]
    assert state.scores() == expected


@pytest.mark.parametrize(
    "pile0, pile1, expected",
    [
        ("1D 2D 3D 4D 5D 8D", "9D 10D", (1, 0)),
        ("9D 10D", "1D 2D 3D 4D 5D 8D", (0, 1)),
        ("1D 2D 3D 4D 5D", "8D 9D 10D", (0, 0)),
    ],
)
def test_diamonds_point(pile0: str, pile1: str, expected: tuple[int, int]) -> None:
    assert finished(pile0, pile1).scores() == expected


def test_haya_point() -> None:
    # One 7 each: the bermila is tied, only the haya is left.
    assert finished("7D", "7C").scores() == (1, 0)
    assert finished("7C", "7D").scores() == (0, 1)


@pytest.mark.parametrize(
    "pile0, pile1, expected",
    [
        ("7C 7P", "7T 6D 6C 6P 6T", (1, 0)),  # more 7s: the 6s do not count
        ("7C 6C", "7P 6P 6T", (0, 1)),  # same number of 7s: the 6s decide
        ("7C 6C", "7P 6P", (0, 0)),  # full tie
    ],
)
def test_bermila_point(pile0: str, pile1: str, expected: tuple[int, int]) -> None:
    assert finished(pile0, pile1).scores() == expected


def test_each_chkobba_scores_one() -> None:
    assert finished(chkobbas=(2, 3)).scores() == (2, 3)


def test_score_details_add_up_to_the_score() -> None:
    state = finished("7D 7C 1D 2D 3D 4D 5D", "7P 6P", chkobbas=(2, 1))
    assert state.score_details(0) == {
        "cards": 0, "diamonds": 1, "haya": 1, "bermila": 1, "chkobbas": 2,
    }
    assert state.score_details(1) == {
        "cards": 0, "diamonds": 0, "haya": 0, "bermila": 0, "chkobbas": 1,
    }
    assert state.scores() == (5, 1)


@pytest.mark.parametrize(
    "chkobbas, expected", [((1, 0), (1, 0)), ((0, 2), (0, 1)), ((1, 1), (0.5, 0.5))]
)
def test_reward(chkobbas: tuple[int, int], expected: tuple[float, float]) -> None:
    state = finished(chkobbas=chkobbas)
    assert (state.reward(0), state.reward(1)) == expected


def test_reward_is_undefined_before_the_end() -> None:
    with pytest.raises(ValueError):
        ChkobbaState.new(random.Random(1)).reward(0)


# --- Whole rounds ---


def play_randomly(state: ChkobbaState, rng: random.Random) -> None:
    while not state.is_terminal():
        state.apply(rng.choice(state.legal_moves()))


def test_playing_on_a_clone_leaves_the_original_unchanged() -> None:
    rng = random.Random(1)
    state = ChkobbaState.new(rng)
    while not state.is_terminal():
        before = copy.deepcopy(state)
        clone = state.clone()
        assert clone == state
        play_randomly(clone, rng)
        assert state == before
        state.apply(rng.choice(state.legal_moves()))


@pytest.mark.parametrize("forced_capture", [True, False])
def test_1000_random_rounds(forced_capture: bool) -> None:
    deck = sorted(new_deck())
    for seed in range(1000):
        rng = random.Random(seed)
        state = ChkobbaState.new(rng, seed % 2, Rules(forced_capture=forced_capture))
        moves = 0
        while not state.is_terminal():
            assert state.current_player == (seed + moves) % 2
            state.apply(rng.choice(state.legal_moves()))
            moves += 1
            all_cards = sum(state.hands + state.piles, state.table + state.deck)
            assert sorted(all_cards) == deck
        assert moves == 36
        assert state.reward(0) + state.reward(1) == 1


# --- Hidden information ---


def random_positions() -> Iterator[ChkobbaState]:
    """All the positions, from start to end, of a few random rounds."""
    for seed in range(20):
        rng = random.Random(seed)
        state = ChkobbaState.new(rng, seed % 2, Rules(forced_capture=seed % 4 < 2))
        yield state
        while not state.is_terminal():
            state.apply(rng.choice(state.legal_moves()))
            yield state


def with_other_hidden_cards(state: ChkobbaState, player: int, rng: random.Random) -> ChkobbaState:
    """Same state, but the cards hidden from `player` (opponent's hand, deck) are reshuffled."""
    other = state.clone()
    hidden = other.hands[1 - player] + other.deck
    rng.shuffle(hidden)
    size = len(other.hands[1 - player])
    other.hands[1 - player], other.deck = hidden[:size], hidden[size:]
    return other


def test_history_records_moves() -> None:
    state = position("5D 1D", "4D 2D", "5C 9P")
    played = [move("5D", "5C"), move("4D")]
    for played_move in played:
        state.apply(played_move)
    assert state.history == played


@pytest.mark.parametrize("player", [0, 1])
def test_observation_content(player: int) -> None:
    state = position("5D 1D", "4D 2D 3D", "5C 9P", deck="6D 6C 6P 6T")
    state.apply(move("5D", "5C"))
    obs = state.observation(player)
    assert obs.player == player
    assert obs.hand == tuple(cards(["1D", "4D 2D 3D"][player]))
    assert obs.opponent_hand_size == [3, 1][player]
    assert obs.deck_size == 4
    assert obs.table == tuple(cards("9P"))
    assert obs.piles == (tuple(cards("5D 5C")), ())
    assert (obs.chkobbas, obs.last_capturer, obs.current_player) == ((0, 0), 0, 1)
    assert obs.history == (move("5D", "5C"),)
    assert obs.rules == state.rules


def test_observation_is_immutable_and_independent_of_state() -> None:
    rng = random.Random(1)
    state = ChkobbaState.new(rng)
    obs = state.observation(0)
    with pytest.raises(FrozenInstanceError):
        obs.table = ()
    hash(obs)  # would fail if a field were a list
    before = copy.deepcopy(obs)
    play_randomly(state, rng)
    assert obs == before


@pytest.mark.parametrize("player", [0, 1])
def test_hidden_cards_change_neither_observation_nor_sample(player: int) -> None:
    rng = random.Random(1)
    different = 0
    for state in random_positions():
        other = with_other_hidden_cards(state, player, rng)
        different += other != state
        obs, other_obs = state.observation(player), other.observation(player)
        assert obs == other_obs
        assert determinize(obs, random.Random(5)) == determinize(other_obs, random.Random(5))
    assert different > 500  # otherwise the test would only compare identical states


@pytest.mark.parametrize("player", [0, 1])
def test_samples_match_observation(player: int) -> None:
    rng = random.Random(1)
    deck = sorted(new_deck())
    for state in random_positions():
        obs = state.observation(player)
        sample = determinize(obs, rng)
        assert sample.observation(player) == obs
        all_cards = sum(sample.hands + sample.piles, sample.table + sample.deck)
        assert sorted(all_cards) == deck


def test_sample_can_be_played_without_changing_observation() -> None:
    rng = random.Random(1)
    obs = ChkobbaState.new(rng).observation(0)
    before = copy.deepcopy(obs)
    sample = determinize(obs, rng)
    play_randomly(sample, rng)
    assert len(sample.history) == 36
    assert obs == before


@pytest.mark.parametrize("player", [0, 1])
def test_opponent_hand_is_known_once_deck_is_empty(player: int) -> None:
    rng = random.Random(1)
    checked = 0
    for state in random_positions():
        if not state.deck:
            sample = determinize(state.observation(player), rng)
            assert sorted(sample.hands[1 - player]) == sorted(state.hands[1 - player])
            checked += 1
    assert checked == 20 * 7  # the last deal: 6 moves, plus the final position


def test_sampling_is_uniform_per_card() -> None:
    rng = random.Random(1)
    obs = ChkobbaState.new(rng).observation(0)
    counts: dict[Card, int] = {}
    for _ in range(3000):
        for card in determinize(obs, rng).hands[1]:
            counts[card] = counts.get(card, 0) + 1
    expected = 3000 * 3 / 33  # 3 cards drawn from the 33 never seen
    assert len(counts) == 33
    assert all(0.7 * expected < count < 1.3 * expected for count in counts.values())


def test_sampling_is_uniform_per_combination() -> None:
    """Detects cards that depend on each other, which counting card by card would miss."""
    rng = random.Random(1)
    state = ChkobbaState.new(rng)
    for _ in range(24):  # after 4 deals: 3 opponent cards and 6 in the deck
        state.apply(rng.choice(state.legal_moves()))
    obs = state.observation(0)
    assert (obs.opponent_hand_size, obs.deck_size) == (3, 6)
    counts = Counter(frozenset(determinize(obs, rng).hands[1]) for _ in range(8400))
    expected = 8400 / 84  # 84 possible hands: 3 cards out of 9
    assert len(counts) == 84
    assert all(0.5 * expected < count < 1.5 * expected for count in counts.values())
