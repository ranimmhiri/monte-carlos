"""Tests of the value function and its training."""

import json
import os
import random
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

from game import Card, ChkobbaState
from train import Sample, choose_training_move, mean_squared_error, random_round_samples, train
from value import FEATURE_NAMES, ValueFunction, features

ROOT = Path(__file__).resolve().parent.parent


def cards(text: str) -> list[Card]:
    """cards("7D 10C") -> [Card(7, "D"), Card(10, "C")]"""
    return [Card(int(word[:-1]), word[-1]) for word in text.split()]


def random_positions() -> Iterator[ChkobbaState]:
    for seed in range(20):
        rng = random.Random(seed)
        state = ChkobbaState.new(rng, seed % 2)
        while not state.is_terminal():
            yield state
            state.apply(rng.choice(state.legal_moves()))


# --- Features ---


def test_features_of_a_known_position() -> None:
    state = ChkobbaState([cards("1C 2C"), cards("3C")], [], cards("4C 5C 8C 9C 10C 1P"), 1)
    state.piles = [cards("7D 6C 1D 2D 3D"), cards("7P 6P 6T")]
    state.chkobbas = [2, 1]
    state.last_capturer = 0
    scaled = [2 / 10, 4 / 3, 0, -1 / 2, 1, 1 / 2, 1, -1]
    progress = 1 - 9 / 36
    assert features(state, 0) == pytest.approx(scaled + [value * progress for value in scaled])
    assert len(FEATURE_NAMES) == len(features(state, 0)) == 16


def test_values_of_both_players_sum_to_one() -> None:
    value = ValueFunction.load()
    for state in random_positions():
        assert features(state, 0) == [-x for x in features(state, 1)]
        assert 0 < value(state, 0) < 1
        assert value(state, 0) + value(state, 1) == pytest.approx(1)


@pytest.mark.parametrize("player", [0, 1])
def test_value_ignores_hidden_cards(player: int) -> None:
    value = ValueFunction.load()
    rng = random.Random(1)
    for state in random_positions():
        other = state.clone()
        hidden = other.hands[1 - player] + other.deck
        rng.shuffle(hidden)
        size = len(other.hands[1 - player])
        other.hands[1 - player], other.deck = hidden[:size], hidden[size:]
        assert value(other, player) == value(state, player)


# --- Learning ---


def test_update_moves_prediction_towards_target() -> None:
    x = [1.0] + [0.0] * 15
    value = ValueFunction()
    assert value.predict(x) == 0.5
    value.update(x, 1.0, 0.1)
    assert value.weights == pytest.approx([0.05] + [0.0] * 15)
    before = value.predict(x)
    value.update(x, 0.0, 0.1)
    assert value.predict(x) < before


def test_save_and_load(tmp_path: Path) -> None:
    value = ValueFunction([i / 7 for i in range(16)])
    path = tmp_path / "models" / "value.json"
    value.save(path, {"rounds": 3})
    assert ValueFunction.load(path).weights == value.weights
    assert json.loads(path.read_text(encoding="utf-8"))["training"] == {"rounds": 3}


@pytest.mark.parametrize("player", [0, 1])
def test_training_policy_picks_the_best_position_for_the_current_player(player: int) -> None:
    # With a positive weight on cards, each player should prefer to capture.
    value = ValueFunction([1.0] + [0.0] * 15)
    state = ChkobbaState([cards("5D 1D"), cards("5D 1D")], cards("5C 9P"), cards("2C"), player)
    for seed in range(20):
        chosen = choose_training_move(state, value, 0.0, random.Random(seed))
        assert chosen.capture == frozenset(cards("5C"))


PRINT_WEIGHTS = """
from train import random_round_samples, train
value, curve = train(50, random_round_samples(5, "validation"))
print(value.weights, curve)
"""


def test_training_does_not_depend_on_hash_seed() -> None:
    outputs = [
        subprocess.run(
            [sys.executable, "-c", PRINT_WEIGHTS],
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


def test_training_without_progress_leaves_its_weights_at_zero() -> None:
    value, _ = train(20, random_round_samples(2, "validation"), use_progress=False)
    assert all(weight != 0 for weight in value.weights[:8])
    assert value.weights[8:] == [0.0] * 8


def self_play_samples(value: ValueFunction, n_rounds: int) -> list[Sample]:
    """Positions from rounds played with the learned policy, on new seeds."""
    samples = []
    for i in range(n_rounds):
        rng = random.Random(f"test:{i}")
        state = ChkobbaState.new(rng, i % 2)
        positions = []
        while not state.is_terminal():
            positions.append(features(state, 0))
            state.apply(choose_training_move(state, value, 0.0, rng))
        samples += [(x, state.reward(0)) for x in positions]
    return samples


def test_learned_value_predicts_unseen_rounds_better_than_one_half() -> None:
    value = ValueFunction.load()
    always_half = ValueFunction()  # zero weights: always answers 0.5
    for samples in (random_round_samples(300, "test"), self_play_samples(value, 300)):
        errors = mean_squared_error(value, samples), mean_squared_error(always_half, samples)
        print(f"Error: {errors[0]:.4f} against {errors[1]:.4f} when always answering 0.5")
        assert errors[0] < errors[1]
