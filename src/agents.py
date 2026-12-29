"""Agents, and the functions that make them play against each other."""

import random
from abc import ABC, abstractmethod

from game import Card, ChkobbaState, Move, Obs, Rules, match_winner
from mcts import (
    Evaluate,
    Node,
    determinized_search,
    most_visited_move,
    search,
    search_worlds,
)
from value import ValueFunction

HAYA = Card(7, "D")


class Agent(ABC):
    """A player: it chooses a move from what it sees, never from the real state."""

    @abstractmethod
    def choose(self, obs: Obs, legal_moves: list[Move], rng: random.Random) -> Move:
        """Return one of the moves in `legal_moves`."""


class RandomAgent(Agent):
    """Plays a random legal move."""

    def choose(self, obs: Obs, legal_moves: list[Move], rng: random.Random) -> Move:
        return rng.choice(legal_moves)


class GreedyAgent(Agent):
    """Takes the best immediate gain, without thinking ahead."""

    def choose(self, obs: Obs, legal_moves: list[Move], rng: random.Random) -> Move:
        best = max(greedy_key(obs, move) for move in legal_moves)
        return rng.choice([move for move in legal_moves if greedy_key(obs, move) == best])


def greedy_key(obs: Obs, move: Move) -> tuple[bool, bool, int, int]:
    """Immediate gain of the move: chkobba, haya, number of diamonds, number of cards.

    Python compares tuples from left to right: a criterion is only used to break ties
    between the previous ones.
    """
    if not move.capture:
        return False, False, 0, 0
    won = [move.card, *move.capture]
    chkobba = len(move.capture) == len(obs.table) and not obs.is_last_move()
    return chkobba, HAYA in won, sum(c.suit == "D" for c in won), len(won)


class ISMCTSAgent(Agent):
    """MCTS that does not see the hidden cards: it searches in possible worlds."""

    evaluate: Evaluate | None = None  # no estimate: simulations run to the end
    rollout_moves: int = 0

    def __init__(self, n_simulations: int = 1000, c: float = 1.41, n_worlds: int = 10) -> None:
        if n_simulations < 1 or n_worlds < 1:
            raise ValueError("At least one simulation and one world are needed")
        self.n_simulations = n_simulations
        self.c = c
        self.n_worlds = n_worlds

    def choose(self, obs: Obs, legal_moves: list[Move], rng: random.Random) -> Move:
        if len(legal_moves) == 1:
            return legal_moves[0]
        return most_visited_move(self.search(obs, rng), rng)

    def search(self, obs: Obs, rng: random.Random) -> Node:
        """Run the simulations and return the merged root: the visits of each move."""
        return determinized_search(
            obs, self.n_simulations, self.n_worlds, self.c, rng, self.evaluate, self.rollout_moves
        )

    def search_worlds(self, obs: Obs, rng: random.Random) -> list[tuple[ChkobbaState, Node]]:
        """Same as `search`, before merging: each world with the root of its tree."""
        return search_worlds(
            obs, self.n_simulations, self.n_worlds, self.c, rng, self.evaluate, self.rollout_moves
        )


class LearnedISMCTS(ISMCTSAgent):
    """ISMCTS with short simulations: a few random moves, then the learned value."""

    def __init__(
        self,
        n_simulations: int = 1000,
        c: float = 1.41,
        n_worlds: int = 10,
        rollout_moves: int = 4,
        evaluate: Evaluate | None = None,
    ) -> None:
        """By default, `evaluate` is the function trained by `train.py`."""
        super().__init__(n_simulations, c, n_worlds)
        if rollout_moves < 0:
            raise ValueError("The number of simulated moves cannot be negative")
        self.rollout_moves = rollout_moves
        self.evaluate = ValueFunction.load() if evaluate is None else evaluate


class OmniscientMCTS:
    """MCTS that sees the opponent's hand and the deck order: the baseline with no hidden card.

    It is not an `Agent`, because it receives the real state instead of an observation.
    """

    def __init__(self, n_simulations: int = 1000, c: float = 1.41) -> None:
        if n_simulations < 1:
            raise ValueError("At least one simulation is needed")
        self.n_simulations = n_simulations
        self.c = c

    def choose_from_state(
        self, state: ChkobbaState, legal_moves: list[Move], rng: random.Random
    ) -> Move:
        if len(legal_moves) == 1:
            return legal_moves[0]
        return most_visited_move(self.search(state, rng), rng)

    def search(self, state: ChkobbaState, rng: random.Random) -> Node:
        """Run the simulations on the real cards and return the root: the visits of each move."""
        return search(state, self.n_simulations, self.c, rng)


Player = Agent | OmniscientMCTS


def choose_move(agent: Player, state: ChkobbaState, rng: random.Random) -> Move:
    """Ask `agent` for its move: only the omniscient one gets the state, and it is a copy."""
    legal_moves = state.legal_moves()
    if isinstance(agent, OmniscientMCTS):
        return agent.choose_from_state(state.clone(), legal_moves, rng)
    return agent.choose(state.observation(state.current_player), legal_moves, rng)


def play_round(
    agent0: Player, agent1: Player, seed: int | str, first_player: int, rules: Rules = Rules()
) -> ChkobbaState:
    """Play a round and return the final state.

    The deal and each agent have their own generator, so an agent that uses more
    randomness does not change the cards.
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
    """Play rounds until someone wins the match and return the totals.

    Player 0 starts the first round, then the first player alternates.
    """
    totals = (0, 0)
    round_index = 0
    while match_winner(totals, rules) is None:
        final = play_round(agent0, agent1, f"{seed}:{round_index}", round_index % 2, rules)
        scores = final.scores()
        totals = (totals[0] + scores[0], totals[1] + scores[1])
        round_index += 1
    return totals
