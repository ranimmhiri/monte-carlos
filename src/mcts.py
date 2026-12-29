"""Monte Carlo Tree Search (UCT), with or without hidden cards."""

import math
import random
from collections.abc import Callable
from dataclasses import dataclass, field

from game import ChkobbaState, Move, Obs, determinize

# Estimates the result of an unfinished round for a player, between 0 and 1.
Evaluate = Callable[[ChkobbaState, int], float]


@dataclass(slots=True)
class Node:
    """Position reached after `move`, played by `player`."""

    move: Move | None  # None for the root
    player: int
    untried: list[Move]  # moves not tried yet from this position
    children: list["Node"] = field(default_factory=list)
    visits: int = 0
    total: float = 0.0  # sum of the rewards, from the point of view of `player`


def new_node(state: ChkobbaState, move: Move | None, rng: random.Random) -> Node:
    """Node for `state`, where `move` has just been played by the other player."""
    untried = [] if state.is_terminal() else state.legal_moves()
    rng.shuffle(untried)
    return Node(move, 1 - state.current_player, untried)


def uct_score(child: Node, parent_visits: int, c: float) -> float:
    """Q/N (exploit the good moves) + c * sqrt(ln(N_parent) / N) (explore the others)."""
    exploration = math.sqrt(math.log(parent_visits) / child.visits)
    return child.total / child.visits + c * exploration


def select_and_expand(
    root: Node, state: ChkobbaState, c: float, rng: random.Random
) -> list[Node]:
    """Go down the tree and add one node to it. Play the moves on `state`.

    Return the path followed, from the root to the last node.
    """
    path = [root]
    node = root
    while not node.untried and node.children:
        parent_visits = node.visits
        node = max(node.children, key=lambda child: uct_score(child, parent_visits, c))
        state.apply(node.move)
        path.append(node)
    if node.untried:
        move = node.untried.pop()
        state.apply(move)
        child = new_node(state, move, rng)
        node.children.append(child)
        path.append(child)
    return path


def rollout(
    state: ChkobbaState, rng: random.Random, evaluate: Evaluate | None, rollout_moves: int
) -> tuple[float, float]:
    """Play at random and return the result for players 0 and 1.

    Without `evaluate`, play until the end of the round. Otherwise, stop after
    `rollout_moves` moves and estimate the rest, unless the round is already over.
    """
    n_moves = 0
    while not state.is_terminal():
        if evaluate is not None and n_moves == rollout_moves:
            estimate = evaluate(state, 0)
            return estimate, 1 - estimate
        state.apply(rng.choice(state.legal_moves()))
        n_moves += 1
    return state.reward(0), state.reward(1)


def backpropagate(path: list[Node], rewards: tuple[float, float]) -> None:
    """Add the result to each node, from the point of view of that node's player."""
    for node in path:
        node.visits += 1
        node.total += rewards[node.player]


def search(
    state: ChkobbaState,
    n_simulations: int,
    c: float,
    rng: random.Random,
    evaluate: Evaluate | None = None,
    rollout_moves: int = 0,
) -> Node:
    """Build a tree with `n_simulations` simulations and return its root.

    `state` is not modified. See `rollout` for `evaluate` and `rollout_moves`.
    """
    root = new_node(state, None, rng)
    for _ in range(n_simulations):
        simulated = state.clone()
        path = select_and_expand(root, simulated, c, rng)
        backpropagate(path, rollout(simulated, rng, evaluate, rollout_moves))
    return root


def merge_roots(roots: list[Node]) -> Node:
    """Add up the visits and rewards of each move across all the trees."""
    merged = Node(None, roots[0].player, [])
    by_move: dict[Move, Node] = {}
    for root in roots:
        merged.visits += root.visits
        for child in root.children:
            if child.move not in by_move:
                by_move[child.move] = Node(child.move, child.player, [])
            by_move[child.move].visits += child.visits
            by_move[child.move].total += child.total
    merged.children = list(by_move.values())
    return merged


def search_worlds(
    obs: Obs,
    n_simulations: int,
    n_worlds: int,
    c: float,
    rng: random.Random,
    evaluate: Evaluate | None = None,
    rollout_moves: int = 0,
) -> list[tuple[ChkobbaState, Node]]:
    """Search in `n_worlds` randomly sampled worlds: return each world and the root of its tree.

    `n_simulations` is the total: it is split between the worlds as evenly as possible.
    """
    n_worlds = min(n_worlds, n_simulations)
    per_world, remainder = divmod(n_simulations, n_worlds)
    searched = []
    for i in range(n_worlds):
        budget = per_world + 1 if i < remainder else per_world
        world = determinize(obs, rng)
        searched.append((world, search(world, budget, c, rng, evaluate, rollout_moves)))
    return searched


def determinized_search(
    obs: Obs,
    n_simulations: int,
    n_worlds: int,
    c: float,
    rng: random.Random,
    evaluate: Evaluate | None = None,
    rollout_moves: int = 0,
) -> Node:
    """Search in several worlds (see `search_worlds`) and merge the roots of the trees."""
    worlds = search_worlds(obs, n_simulations, n_worlds, c, rng, evaluate, rollout_moves)
    return merge_roots([root for _, root in worlds])


def most_visited_move(root: Node, rng: random.Random) -> Move:
    """Most visited move; ties go to the best total reward, then to chance."""
    best = max((child.visits, child.total) for child in root.children)
    return rng.choice([n.move for n in root.children if (n.visits, n.total) == best])
