"""What the agents think, for the pages of the app: one search in detail, and duels.

A duel shows every card, so the omniscient agent is allowed here. Nothing in this module is
used during a match against a human (see `match_service.py`).
"""

import random
import threading
import time
from dataclasses import dataclass, field
from itertools import count
from math import comb

from agents import GreedyAgent, ISMCTSAgent, OmniscientMCTS, Player, choose_move
from game import Card, ChkobbaState, Move, Obs, unseen_cards
from match_service import MoveVotes, build_opponent, move_votes
from mcts import Node, merge_roots, most_visited_move
from value import ValueFunction

NAMES = {
    "random": "Random",
    "greedy": "Greedy",
    "ismcts": "ISMCTS",
    "learned": "Learned ISMCTS",
    "omniscient": "Omniscient",
}
SEARCHERS = ("ismcts", "learned", "omniscient")


def build_agent(name: str, n_simulations: int) -> Player:
    """Any agent, the omniscient one included."""
    if name == "omniscient":
        return OmniscientMCTS(n_simulations)
    return build_opponent(name, n_simulations)


def think(
    agent: Player, state: ChkobbaState, rng: random.Random
) -> tuple[Move, tuple[MoveVotes, ...]]:
    """Move of the agent, the same as `choose_move`, with the votes of its search.

    There is no vote for an agent that does not search, or when a single move is possible.
    """
    if len(state.legal_moves()) == 1 or not isinstance(agent, (ISMCTSAgent, OmniscientMCTS)):
        return choose_move(agent, state, rng), ()
    if isinstance(agent, OmniscientMCTS):
        root = agent.search(state.clone(), rng)
    else:
        root = agent.search(state.observation(state.current_player), rng)
    return most_visited_move(root, rng), move_votes(root)


# --- One search in detail ---


@dataclass(frozen=True)
class Branch:
    """Part of a search tree, small enough to be drawn."""

    move: Move | None  # None for the root
    player: int
    visits: int
    mean_reward: float  # from the point of view of `player`
    children: tuple["Branch", ...]


@dataclass(frozen=True)
class World:
    """One imagined deal and what its search found."""

    opponent_hand: tuple[Card, ...]
    votes: tuple[MoveVotes, ...]
    tree: Branch


@dataclass(frozen=True)
class Insight:
    """A whole search, from what the agent sees to the move it plays."""

    obs: Obs
    n_possible_hands: int  # number of hands the opponent could hold
    worlds: tuple[World, ...]
    votes: tuple[MoveVotes, ...]  # all the worlds added up
    chosen: Move
    seconds: float
    real_hand: tuple[Card, ...]  # what the agent could not see
    omniscient_move: Move  # choice of the agent that sees every card


def example_position(number: int, min_choices: int = 3) -> ChkobbaState:
    """Position where player 0 has several moves, taken from a round between greedy agents.

    The same number always gives the same position. The first moves are skipped, so that the
    players have already won some cards, and so are the rounds that look already decided.
    """
    agent = GreedyAgent()
    value = ValueFunction.load()
    first_move = 6 + 5 * number % 18
    for attempt in count():
        seed = f"demo:{number}:{attempt}"
        rng = random.Random(f"{seed}:moves")
        state = ChkobbaState.new(random.Random(f"{seed}:deal"))
        while not state.is_terminal():
            if (
                len(state.history) >= first_move
                and state.current_player == 0
                and len(state.hands[1]) >= 2
                and len(state.legal_moves()) >= min_choices
                and 0.35 < value(state, 0) < 0.65
            ):
                return state
            state.apply(choose_move(agent, state, rng))


def draw_branch(node: Node, depth: int, width: int) -> Branch:
    """Copy the top of a tree: `depth` levels, and the `width` most visited replies.

    All the moves of the root are kept.
    """
    children = sorted(node.children, key=lambda child: child.visits, reverse=True)
    if node.move is not None:
        children = children[:width]
    return Branch(
        node.move,
        node.player,
        node.visits,
        node.total / node.visits,
        tuple(draw_branch(child, depth - 1, width) for child in children) if depth else (),
    )


def explain_move(state: ChkobbaState, name: str, n_simulations: int, seed: str) -> Insight:
    """Run the search of the current player ("ismcts" or "learned") and keep every step."""
    agent = build_agent(name, n_simulations)
    if not isinstance(agent, ISMCTSAgent):
        raise ValueError(f"{name} does not imagine worlds")
    player = state.current_player
    obs = state.observation(player)
    rng = random.Random(f"{seed}:p{player}")
    start = time.perf_counter()
    searched = agent.search_worlds(obs, rng)
    merged = merge_roots([root for _, root in searched])
    chosen = most_visited_move(merged, rng)
    seconds = time.perf_counter() - start
    omniscient_rng = random.Random(f"{seed}:omniscient")
    return Insight(
        obs=obs,
        n_possible_hands=comb(len(unseen_cards(obs)), obs.opponent_hand_size),
        worlds=tuple(
            World(tuple(sorted(world.hands[1 - player])), move_votes(root),
                  draw_branch(root, depth=2, width=3))
            for world, root in searched
        ),
        votes=move_votes(merged),
        chosen=chosen,
        seconds=seconds,
        real_hand=tuple(sorted(state.hands[1 - player])),
        omniscient_move=choose_move(OmniscientMCTS(n_simulations), state, omniscient_rng),
    )


# --- Duels ---


@dataclass
class Duel:
    """A round between two agents, one move at a time, with the seeds of `play_round`."""

    names: tuple[str, str]
    n_simulations: int
    agents: tuple[Player, Player]
    state: ChkobbaState
    rngs: tuple[random.Random, random.Random]
    votes: list[tuple[MoveVotes, ...]] = field(default_factory=list)  # one entry per move
    # Expected result of player 0 after each move, the start included. It is the learned value
    # function until the end of the round, then the real result.
    estimates: list[float] = field(default_factory=lambda: [0.5])
    # Held while a card is played: an interface may ask twice at the same time.
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)


def create_duel(
    name0: str, name1: str, seed: int | str, n_simulations: int = 500, first_player: int = 0
) -> Duel:
    return Duel(
        (name0, name1),
        n_simulations,
        (build_agent(name0, n_simulations), build_agent(name1, n_simulations)),
        ChkobbaState.new(random.Random(f"{seed}:deal"), first_player),
        (random.Random(f"{seed}:p0"), random.Random(f"{seed}:p1")),
    )


def play_next(duel: Duel, value: ValueFunction, move_number: int | None = None) -> Move | None:
    """Let the agent whose turn it is play one card.

    `move_number` is the number of cards already played for the caller. If another call has
    played since, nothing happens and the answer is None: a double click plays one card.
    """
    with duel.lock:
        state = duel.state
        if move_number is not None and move_number != len(state.history):
            return None
        if state.is_terminal():
            raise ValueError("The round is over")
        player = state.current_player
        move, votes = think(duel.agents[player], state, duel.rngs[player])
        state.apply(move)
        duel.votes.append(votes)
        duel.estimates.append(state.reward(0) if state.is_terminal() else value(state, 0))
        return move
