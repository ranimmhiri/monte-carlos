"""Tests de la recherche MCTS et des agents qui l'utilisent."""

import copy
import math
import os
import random
import subprocess
import sys
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pytest

import mcts
from agents import (
    GreedyAgent,
    ISMCTSAgent,
    LearnedISMCTS,
    OmniscientMCTS,
    RandomAgent,
    choose_move,
    play_round,
)
from game import Card, ChkobbaState, Move, Obs
from mcts import Node, determinized_search, merge_roots, most_visited_move, search, uct_score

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
        # Le paquet est vide : l'agent sans triche connaît lui aussi la main adverse.
        fair_agent = ISMCTSAgent(n_simulations=3000)
        chosen = fair_agent.choose(state.observation(player), list(values), random.Random(seed))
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


# --- Agent à information cachée ---


@pytest.mark.parametrize(
    "n_simulations, n_worlds, budgets",
    [(1000, 10, [100] * 10), (23, 10, [3] * 3 + [2] * 7), (4, 10, [1] * 4), (7, 1, [7])],
)
def test_simulations_are_split_between_worlds(
    n_simulations: int, n_worlds: int, budgets: list[int], monkeypatch: pytest.MonkeyPatch
) -> None:
    used = []

    def counting_search(state: ChkobbaState, budget: int, *options: object) -> Node:
        root = search(state, budget, *options)
        used.append(root.visits)
        return root

    monkeypatch.setattr(mcts, "search", counting_search)
    obs = random_position(1, 24).observation(0)
    root = determinized_search(obs, n_simulations, n_worlds, 1.41, random.Random(1))
    assert used == budgets
    assert root.visits == sum(child.visits for child in root.children) == n_simulations


def test_worlds_are_different_and_match_observation(monkeypatch: pytest.MonkeyPatch) -> None:
    worlds = []

    def recording_search(state: ChkobbaState, budget: int, *options: object) -> Node:
        worlds.append(state.clone())
        return search(state, budget, *options)

    monkeypatch.setattr(mcts, "search", recording_search)
    obs = random_position(1, 0).observation(1)
    determinized_search(obs, 10, 10, 1.41, random.Random(1))
    assert all(world.observation(1) == obs for world in worlds)
    assert len({tuple(world.deck) for world in worlds}) == 10


def test_merge_adds_visits_and_rewards_of_each_move() -> None:
    a, b = move("1D"), move("2D")
    first = Node(None, 1, [], [Node(a, 0, [], [], 3, 2.0), Node(b, 0, [], [], 1, 0.5)], 4)
    second = Node(None, 1, [], [Node(b, 0, [], [], 4, 1.0)], 4)
    merged = merge_roots([first, second])
    assert merged.visits == 8
    stats = [(n.move, n.player, n.visits, n.total) for n in merged.children]
    assert stats == [(a, 0, 3, 2.0), (b, 0, 5, 1.5)]


def with_other_hidden_cards(state: ChkobbaState, player: int, rng: random.Random) -> ChkobbaState:
    """Même état, mais la main adverse et le paquet vus par `player` sont remélangés."""
    other = state.clone()
    hidden = other.hands[1 - player] + other.deck
    rng.shuffle(hidden)
    size = len(other.hands[1 - player])
    other.hands[1 - player], other.deck = hidden[:size], hidden[size:]
    return other


@pytest.mark.parametrize("agent_type", [ISMCTSAgent, LearnedISMCTS])
def test_choice_does_not_depend_on_hidden_cards(agent_type: type[ISMCTSAgent]) -> None:
    agent = agent_type(n_simulations=50)
    for seed in range(20):
        state = random_position(seed, seed)
        player = state.current_player
        other = with_other_hidden_cards(state, player, random.Random(seed))
        assert other != state
        # On passe par choose_move, comme en partie : une fuite à cet endroit se verrait aussi.
        choices = [choose_move(agent, s, random.Random(seed)) for s in (state, other)]
        assert choices[0] == choices[1]


class CheckedChoices:
    """Vérifie chacun de ses choix, et qu'il ne reçoit qu'une observation."""

    n_choices = 0

    def choose(self, obs: Obs, legal_moves: list[Move], rng: random.Random) -> Move:
        assert type(obs) is Obs
        chosen = super().choose(obs, legal_moves, rng)
        assert chosen in legal_moves
        self.n_choices += 1
        return chosen


class CheckedISMCTS(CheckedChoices, ISMCTSAgent):
    pass


class CheckedLearnedISMCTS(CheckedChoices, LearnedISMCTS):
    pass


@pytest.mark.parametrize("n_simulations", [1, 5, 30])
@pytest.mark.parametrize("agent_type", [CheckedISMCTS, CheckedLearnedISMCTS])
def test_always_returns_a_legal_move(agent_type: type[ISMCTSAgent], n_simulations: int) -> None:
    agents = agent_type(n_simulations), agent_type(n_simulations)
    for seed in range(3):
        play_round(*agents, seed, seed % 2)
    assert [agent.n_choices for agent in agents] == [54, 54]


def test_single_legal_move_needs_no_search() -> None:
    state = ChkobbaState([cards("7P"), cards("1D")], cards("7D"), [])
    rng = random.Random(1)
    before = rng.getstate()
    chosen = ISMCTSAgent().choose(state.observation(0), state.legal_moves(), rng)
    assert chosen == move("7P", "7D")
    assert rng.getstate() == before


@pytest.mark.parametrize("settings", [{"n_simulations": 0}, {"n_worlds": 0}])
def test_invalid_settings_are_rejected(settings: dict[str, int]) -> None:
    with pytest.raises(ValueError):
        ISMCTSAgent(**settings)


# --- Agent avec fonction de valeur ---


@pytest.mark.parametrize("rollout_moves", [0, 4])
def test_evaluation_replaces_the_end_of_the_simulation(rollout_moves: int) -> None:
    state = random_position(1, 10)
    evaluated = []

    def evaluate(position: ChkobbaState, player: int) -> float:
        evaluated.append(len(position.history))
        return 0.75 if player == 0 else 0.25

    root = search(state, 1, 1.41, random.Random(1), evaluate, rollout_moves)
    assert evaluated == [10 + 1 + rollout_moves]  # un coup ajouté à l'arbre, puis le hasard
    child = root.children[0]
    assert child.total == (0.75 if child.player == 0 else 0.25)


def test_real_reward_is_used_when_the_round_ends_first() -> None:
    def forbidden(position: ChkobbaState, player: int) -> float:
        raise AssertionError("estimation inutile : la manche est finie")

    state = random_position(1, 32)  # 4 coups avant la fin
    with_evaluation = search(state, 50, 1.41, random.Random(1), forbidden, 4)
    assert with_evaluation == search(state, 50, 1.41, random.Random(1))


def test_learned_agent_uses_exactly_n_simulations(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []

    def recording_search(state: ChkobbaState, budget: int, *options: object) -> Node:
        root = search(state, budget, *options)
        calls.append((root.visits, *options[2:]))
        return root

    monkeypatch.setattr(mcts, "search", recording_search)
    state = random_position(1, 0)
    agent = LearnedISMCTS(n_simulations=103)
    agent.choose(state.observation(1), state.legal_moves(), random.Random(1))
    assert sum(call[0] for call in calls) == 103
    assert {call[1:] for call in calls} == {(agent.evaluate, 4)}


def test_negative_rollout_is_rejected() -> None:
    with pytest.raises(ValueError):
        LearnedISMCTS(rollout_moves=-1)


PRINT_ROUND = """
from agents import ISMCTSAgent, LearnedISMCTS, OmniscientMCTS, play_round
for opponent in (ISMCTSAgent(n_simulations=30), LearnedISMCTS(n_simulations=30)):
    final = play_round(OmniscientMCTS(n_simulations=30), opponent, 1, 0)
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


def ismcts_against_random(seed: int) -> float:
    return play_round(ISMCTSAgent(n_simulations=200), RandomAgent(), seed, seed % 2).reward(0)


def learned_against_random(seed: int) -> float:
    return play_round(LearnedISMCTS(n_simulations=200), RandomAgent(), seed, seed % 2).reward(0)


@pytest.mark.slow
@pytest.mark.parametrize(
    "play", [omniscient_against_greedy, ismcts_against_random, learned_against_random]
)
def test_beats_opponent_over_200_rounds(play: Callable[[int], float]) -> None:
    # La moitié des coeurs seulement, pour laisser l'ordinateur utilisable.
    with ProcessPoolExecutor(max(1, (os.cpu_count() or 2) // 2)) as pool:
        rewards = list(pool.map(play, range(200)))
    wins, draws, losses = (rewards.count(value) for value in (1.0, 0.5, 0.0))
    print(f"{play.__name__} : {wins} gagnées, {draws} nulles, {losses} perdues")
    assert wins > losses
