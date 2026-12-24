"""Tests des règles du jeu."""

import os
import random
import subprocess
import sys
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from game import Card, ChkobbaState, Move, Rules, new_deck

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
    """Mêmes coups, sans doublon, quel que soit l'ordre."""
    return len(actual) == len(expected) and set(actual) == set(expected)


# --- Cartes et donne ---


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


# --- Coups légaux ---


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


# Tables de 10 cartes : beaucoup de sommes, donc un ordre instable se verrait.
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


def test_move_order_does_not_depend_on_hash_seed() -> None:
    outputs = [
        subprocess.run(
            [sys.executable, "-c", PRINT_MOVES],
            cwd=ROOT,
            env={**os.environ, "PYTHONHASHSEED": hash_seed},
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        for hash_seed in ("1", "2")
    ]
    assert outputs[0]
    assert outputs[0] == outputs[1]
