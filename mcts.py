"""Recherche arborescente Monte Carlo (UCT) sur un état dont toutes les cartes sont connues."""

import math
import random
from dataclasses import dataclass, field

from game import ChkobbaState, Move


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


def rollout(state: ChkobbaState, rng: random.Random) -> None:
    """Joue au hasard jusqu'à la fin de la manche."""
    while not state.is_terminal():
        state.apply(rng.choice(state.legal_moves()))


def backpropagate(path: list[Node], state: ChkobbaState) -> None:
    """Ajoute le résultat à chaque noeud, du point de vue du joueur de ce noeud."""
    rewards = (state.reward(0), state.reward(1))
    for node in path:
        node.visits += 1
        node.total += rewards[node.player]


def search(state: ChkobbaState, n_simulations: int, c: float, rng: random.Random) -> Node:
    """Construit un arbre en `n_simulations` simulations et renvoie sa racine.

    `state` n'est pas modifié.
    """
    root = new_node(state, None, rng)
    for _ in range(n_simulations):
        simulated = state.clone()
        path = select_and_expand(root, simulated, c, rng)
        rollout(simulated, rng)
        backpropagate(path, simulated)
    return root


def most_visited_move(root: Node, rng: random.Random) -> Move:
    """Coup le plus visité ; à égalité, la meilleure récompense totale, puis le hasard."""
    best = max((child.visits, child.total) for child in root.children)
    return rng.choice([n.move for n in root.children if (n.visits, n.total) == best])
