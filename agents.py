"""Agents de référence, et fonctions qui les font jouer l'un contre l'autre."""

import random
from abc import ABC, abstractmethod

from game import Card, ChkobbaState, Move, Obs, Rules, match_winner

HAYA = Card(7, "D")


class Agent(ABC):
    """Un joueur : il choisit un coup d'après ce qu'il voit, jamais d'après l'état réel."""

    @abstractmethod
    def choose(self, obs: Obs, legal_moves: list[Move], rng: random.Random) -> Move:
        """Renvoie un des coups de `legal_moves`."""


class RandomAgent(Agent):
    """Joue un coup légal au hasard."""

    def choose(self, obs: Obs, legal_moves: list[Move], rng: random.Random) -> Move:
        return rng.choice(legal_moves)


class GreedyAgent(Agent):
    """Prend le meilleur gain immédiat, sans penser à la suite."""

    def choose(self, obs: Obs, legal_moves: list[Move], rng: random.Random) -> Move:
        best = max(greedy_key(obs, move) for move in legal_moves)
        return rng.choice([move for move in legal_moves if greedy_key(obs, move) == best])


def greedy_key(obs: Obs, move: Move) -> tuple[bool, bool, int, int]:
    """Gain immédiat du coup : chkobba, haya, nombre de carreaux, nombre de cartes.

    Python compare les tuples de gauche à droite : un critère ne sert qu'à départager
    les précédents.
    """
    if not move.capture:
        return False, False, 0, 0
    won = [move.card, *move.capture]
    chkobba = len(move.capture) == len(obs.table) and not obs.is_last_move()
    return chkobba, HAYA in won, sum(c.suit == "D" for c in won), len(won)


def play_round(
    agent0: Agent, agent1: Agent, seed: int | str, first_player: int, rules: Rules = Rules()
) -> ChkobbaState:
    """Joue une manche et renvoie l'état final.

    La donne et chaque agent ont leur propre générateur : un agent qui consomme plus
    de hasard ne change donc pas les cartes.
    """
    agents = (agent0, agent1)
    rngs = (random.Random(f"{seed}:p0"), random.Random(f"{seed}:p1"))
    state = ChkobbaState.new(random.Random(f"{seed}:deal"), first_player, rules)
    while not state.is_terminal():
        player = state.current_player
        obs = state.observation(player)
        state.apply(agents[player].choose(obs, state.legal_moves(), rngs[player]))
    return state


def play_match(
    agent0: Agent, agent1: Agent, seed: int | str, rules: Rules = Rules()
) -> tuple[int, int]:
    """Enchaîne les manches jusqu'à la victoire et renvoie les totaux.

    Le joueur 0 commence la première manche, puis on alterne.
    """
    totals = (0, 0)
    round_index = 0
    while match_winner(totals, rules) is None:
        final = play_round(agent0, agent1, f"{seed}:{round_index}", round_index % 2, rules)
        scores = final.scores()
        totals = (totals[0] + scores[0], totals[1] + scores[1])
        round_index += 1
    return totals
