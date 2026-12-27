"""Recherche arborescente Monte Carlo (UCT), avec ou sans cartes cachées."""

import math
import random
from collections.abc import Callable
from dataclasses import dataclass, field

from game import ChkobbaState, Move, Obs, determinize

# Estime le résultat d'une manche en cours pour un joueur, entre 0 et 1.
Evaluate = Callable[[ChkobbaState, int], float]


@dataclass(slots=True)
class Node:
    """Position atteinte après `move`, joué par `player`."""

    move: Move | None  # None pour la racine
    player: int
    untried: list[Move]  # coups pas encore essayés depuis cette position
    children: list["Node"] = field(default_factory=list)
    visits: int = 0
    total: float = 0.0  # somme des récompenses, du point de vue de `player`


def new_node(state: ChkobbaState, move: Move | None, rng: random.Random) -> Node:
    """Noeud pour `state`, où `move` vient d'être joué par l'autre joueur."""
    untried = [] if state.is_terminal() else state.legal_moves()
    rng.shuffle(untried)
    return Node(move, 1 - state.current_player, untried)


def uct_score(child: Node, parent_visits: int, c: float) -> float:
    """Q/N (exploiter les bons coups) + c * sqrt(ln(N_parent) / N) (explorer les autres)."""
    exploration = math.sqrt(math.log(parent_visits) / child.visits)
    return child.total / child.visits + c * exploration


def select_and_expand(
    root: Node, state: ChkobbaState, c: float, rng: random.Random
) -> list[Node]:
    """Descend dans l'arbre et y ajoute un noeud. Joue les coups sur `state`.

    Renvoie le chemin suivi, de la racine au dernier noeud.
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
    """Joue au hasard et renvoie le résultat pour les joueurs 0 et 1.

    Sans `evaluate`, on joue jusqu'à la fin de la manche. Sinon, on s'arrête après
    `rollout_moves` coups et on estime la suite, sauf si la manche est déjà finie.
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
    """Ajoute le résultat à chaque noeud, du point de vue du joueur de ce noeud."""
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
    """Construit un arbre en `n_simulations` simulations et renvoie sa racine.

    `state` n'est pas modifié. Voir `rollout` pour `evaluate` et `rollout_moves`.
    """
    root = new_node(state, None, rng)
    for _ in range(n_simulations):
        simulated = state.clone()
        path = select_and_expand(root, simulated, c, rng)
        backpropagate(path, rollout(simulated, rng, evaluate, rollout_moves))
    return root


def merge_roots(roots: list[Node]) -> Node:
    """Additionne les visites et récompenses de chaque coup dans tous les arbres."""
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


def determinized_search(
    obs: Obs,
    n_simulations: int,
    n_worlds: int,
    c: float,
    rng: random.Random,
    evaluate: Evaluate | None = None,
    rollout_moves: int = 0,
) -> Node:
    """Cherche dans `n_worlds` mondes tirés au hasard, avec un arbre indépendant par monde.

    `n_simulations` est le total : il est réparti entre les mondes à une unité près.
    """
    n_worlds = min(n_worlds, n_simulations)
    per_world, remainder = divmod(n_simulations, n_worlds)
    roots = []
    for i in range(n_worlds):
        budget = per_world + 1 if i < remainder else per_world
        world = determinize(obs, rng)
        roots.append(search(world, budget, c, rng, evaluate, rollout_moves))
    return merge_roots(roots)


def most_visited_move(root: Node, rng: random.Random) -> Move:
    """Coup le plus visité ; à égalité, la meilleure récompense totale, puis le hasard."""
    best = max((child.visits, child.total) for child in root.children)
    return rng.choice([n.move for n in root.children if (n.visits, n.total) == best])
