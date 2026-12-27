"""Agents, et fonctions qui les font jouer l'un contre l'autre."""

import random
from abc import ABC, abstractmethod

from game import Card, ChkobbaState, Move, Obs, Rules, match_winner
from mcts import Evaluate, determinized_search, most_visited_move, search
from value import ValueFunction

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


class ISMCTSAgent(Agent):
    """MCTS qui ne voit pas les cartes cachées : il cherche dans des mondes possibles."""

    evaluate: Evaluate | None = None  # sans estimation : simulations jusqu'à la fin
    rollout_moves: int = 0

    def __init__(self, n_simulations: int = 1000, c: float = 1.41, n_worlds: int = 10) -> None:
        if n_simulations < 1 or n_worlds < 1:
            raise ValueError("Il faut au moins une simulation et un monde")
        self.n_simulations = n_simulations
        self.c = c
        self.n_worlds = n_worlds

    def choose(self, obs: Obs, legal_moves: list[Move], rng: random.Random) -> Move:
        if len(legal_moves) == 1:
            return legal_moves[0]
        root = determinized_search(
            obs, self.n_simulations, self.n_worlds, self.c, rng, self.evaluate, self.rollout_moves
        )
        return most_visited_move(root, rng)


class LearnedISMCTS(ISMCTSAgent):
    """ISMCTS aux simulations courtes : quelques coups au hasard, puis la valeur apprise."""

    def __init__(
        self,
        n_simulations: int = 1000,
        c: float = 1.41,
        n_worlds: int = 10,
        rollout_moves: int = 4,
        evaluate: Evaluate | None = None,
    ) -> None:
        """Par défaut, `evaluate` est la fonction entraînée par `train.py`."""
        super().__init__(n_simulations, c, n_worlds)
        if rollout_moves < 0:
            raise ValueError("Le nombre de coups simulés ne peut pas être négatif")
        self.rollout_moves = rollout_moves
        self.evaluate = ValueFunction.load() if evaluate is None else evaluate


class OmniscientMCTS:
    """MCTS qui voit la main adverse et l'ordre du paquet : la référence sans carte cachée.

    Ce n'est pas un `Agent`, car il reçoit l'état réel au lieu d'une observation.
    """

    def __init__(self, n_simulations: int = 1000, c: float = 1.41) -> None:
        if n_simulations < 1:
            raise ValueError("Il faut au moins une simulation")
        self.n_simulations = n_simulations
        self.c = c

    def choose_from_state(
        self, state: ChkobbaState, legal_moves: list[Move], rng: random.Random
    ) -> Move:
        if len(legal_moves) == 1:
            return legal_moves[0]
        return most_visited_move(search(state, self.n_simulations, self.c, rng), rng)


Player = Agent | OmniscientMCTS


def choose_move(agent: Player, state: ChkobbaState, rng: random.Random) -> Move:
    """Demande son coup à `agent` : seul l'omniscient reçoit l'état, et c'est une copie."""
    legal_moves = state.legal_moves()
    if isinstance(agent, OmniscientMCTS):
        return agent.choose_from_state(state.clone(), legal_moves, rng)
    return agent.choose(state.observation(state.current_player), legal_moves, rng)


def play_round(
    agent0: Player, agent1: Player, seed: int | str, first_player: int, rules: Rules = Rules()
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
        state.apply(choose_move(agents[player], state, rngs[player]))
    return state


def play_match(
    agent0: Player, agent1: Player, seed: int | str, rules: Rules = Rules()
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
