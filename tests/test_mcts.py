"""Tests de la recherche MCTS et de l'agent omniscient."""

import copy
import math
import os
import random
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pytest

from agents import GreedyAgent, OmniscientMCTS, RandomAgent, play_round
from game import Card, ChkobbaState, Move
from mcts import Node, most_visited_move, search, uct_score

ROOT = Path(__file__).resolve().parent.parent


def cards(text: str) -> list[Card]:
    """cards("7D 10C") -> [Card(7, "D"), Card(10, "C")]"""
    return [Card(int(word[:-1]), word[-1]) for word in text.split()]


def move(card: str, capture: str = "") -> Move:
    return Move(cards(card)[0], frozenset(cards(capture)))


def random_position(seed: int, n_moves: int) -> ChkobbaState:
    rng = random.Random(seed)
    state = ChkobbaState.new(rng, seed % 2)
    for _ in range(n_moves):
        state.apply(rng.choice(state.legal_moves()))
    return state


def all_nodes(root: Node) -> list[Node]:
    return [root] + [node for child in root.children for node in all_nodes(child)]


# --- Arbre ---


def test_uct_score() -> None:
    child = Node(None, 0, [], visits=4, total=3.0)
    assert uct_score(child, 10, 0.0) == 0.75
    assert uct_score(child, 10, 2.0) == pytest.approx(0.75 + 2 * math.sqrt(math.log(10) / 4))


def test_every_simulation_is_counted_once() -> None:
    state = random_position(1, 24)
    root = search(state, 300, 1.41, random.Random(1))
    assert root.visits == 300
    assert sum(child.visits for child in root.children) == 300
    assert {child.move for child in root.children} == set(state.legal_moves())
    for node in all_nodes(root):
        assert 0 <= node.total <= node.visits
        # La première visite d'un noeud s'arrête sur lui, les suivantes vont plus loin.
        if node is not root and node.children:
            assert sum(child.visits for child in node.children) == node.visits - 1


def test_unvisited_moves_are_tried_first() -> None:
    state = random_position(1, 0)
    n_moves = len(state.legal_moves())
    root = search(state, n_moves, 1.41, random.Random(1))
    assert [child.visits for child in root.children] == [1] * n_moves


def test_nodes_store_the_player_who_moved() -> None:
    state = random_position(1, 30)
    root = search(state, 500, 1.41, random.Random(1))

    def check(node: Node, position: ChkobbaState) -> None:
        for child in node.children:
            assert child.player == position.current_player
            after = position.clone()
            after.apply(child.move)
            check(child, after)

    check(root, state)


def test_search_leaves_state_unchanged() -> None:
    state = random_position(1, 10)
    before = copy.deepcopy(state)
    search(state, 50, 1.41, random.Random(1))
    assert state == before


def test_most_visited_move_and_ties() -> None:
    a, b, c = move("1D"), move("2D"), move("3D")

    def chosen(*stats: tuple[Move, int, float]) -> set[Move]:
        root = Node(None, 1, [], [Node(m, 0, [], [], n, q) for m, n, q in stats])
        return {most_visited_move(root, random.Random(seed)) for seed in range(30)}

    assert chosen((a, 5, 1.0), (b, 4, 4.0)) == {a}
    assert chosen((a, 5, 1.0), (b, 5, 2.0)) == {b}
    assert chosen((a, 5, 2.0), (b, 5, 2.0), (c, 4, 4.0)) == {a, b}


# --- Agent omniscient ---


@pytest.mark.parametrize("player", [0, 1])
def test_finds_obvious_winning_move(player: int) -> None:
    # Prendre le 7 de carreau donne la haya et la bermila ; sinon l'adversaire le prend.
    hands = [cards("7P 1C"), cards("7C")]
    if player == 1:
        hands.reverse()
    state = ChkobbaState(hands, cards("7D 9T"), [], player)
    for seed in range(10):
        agent = OmniscientMCTS(n_simulations=100)
        chosen = agent.choose_from_state(state, state.legal_moves(), random.Random(seed))
        assert chosen == move("7P", "7D")


def exact_value(state: ChkobbaState, player: int) -> float:
    """Résultat pour `player` si les deux jouent parfaitement (exploration complète)."""
    if state.is_terminal():
        return state.reward(player)
    values = []
    for legal_move in state.legal_moves():
        after = state.clone()
        after.apply(legal_move)
        values.append(exact_value(after, player))
    return max(values) if state.current_player == player else min(values)


def test_agrees_with_exhaustive_search_at_the_end() -> None:
    """Sur la dernière donne, le coup choisi est optimal, même face à une bonne défense."""
    checked = [0, 0]
    for seed in range(200):
        state = random_position(seed, 30)
        player = state.current_player
        values = {}
        for legal_move in state.legal_moves():
            after = state.clone()
            after.apply(legal_move)
            values[legal_move] = exact_value(after, player)
        if len(set(values.values())) == 1 or checked[player] == 8:
            continue  # tous les coups se valent : rien à vérifier
        agent = OmniscientMCTS(n_simulations=1000)
        chosen = agent.choose_from_state(state, list(values), random.Random(seed))
        assert values[chosen] == max(values.values())
        checked[player] += 1
    assert checked == [8, 8]


def test_single_legal_move_is_played_without_searching() -> None:
    state = ChkobbaState([cards("7P"), cards("1D")], cards("7D"), [])
    rng = random.Random(1)
    before = rng.getstate()
    assert OmniscientMCTS().choose_from_state(state, state.legal_moves(), rng) == move("7P", "7D")
    assert rng.getstate() == before


def test_at_least_one_simulation_is_required() -> None:
    with pytest.raises(ValueError):
        OmniscientMCTS(n_simulations=0)


class VandalMCTS(OmniscientMCTS):
    """Abîme l'état reçu avant de choisir."""

    def choose_from_state(
        self, state: ChkobbaState, legal_moves: list[Move], rng: random.Random
    ) -> Move:
        state.deck.clear()
        state.hands[1 - state.current_player].clear()
        return rng.choice(legal_moves)


def test_agent_only_gets_a_copy_of_the_state() -> None:
    assert len(play_round(VandalMCTS(), RandomAgent(), 1, 0).history) == 36


PRINT_ROUND = """
from agents import GreedyAgent, OmniscientMCTS, play_round
final = play_round(OmniscientMCTS(n_simulations=30), GreedyAgent(), 1, 0)
print([(m.card, sorted(m.capture)) for m in final.history], final.scores())
"""


def test_choices_do_not_depend_on_hash_seed() -> None:
    outputs = [
        subprocess.run(
            [sys.executable, "-c", PRINT_ROUND],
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


# --- Force de jeu ---


def omniscient_against_greedy(seed: int) -> float:
    return play_round(OmniscientMCTS(n_simulations=500), GreedyAgent(), seed, seed % 2).reward(0)


@pytest.mark.slow
def test_omniscient_beats_greedy() -> None:
    # La moitié des coeurs seulement, pour laisser l'ordinateur utilisable.
    with ProcessPoolExecutor(max(1, (os.cpu_count() or 2) // 2)) as pool:
        rewards = list(pool.map(omniscient_against_greedy, range(200)))
    wins, draws, losses = (rewards.count(value) for value in (1.0, 0.5, 0.0))
    print(f"Omniscient contre glouton : {wins} gagnées, {draws} nulles, {losses} perdues")
    assert wins > losses
