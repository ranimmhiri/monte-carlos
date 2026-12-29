"""Match between a human and an agent, one move at a time, for the interfaces.

The interfaces read a match through `view()`, which never contains a hidden card.
"""

import random
import threading
from dataclasses import dataclass, field

from agents import (
    Agent,
    GreedyAgent,
    ISMCTSAgent,
    LearnedISMCTS,
    RandomAgent,
    choose_move,
)
from game import Card, ChkobbaState, Move, Obs, Rules, bermila_key, match_winner
from mcts import Node

HUMAN, AI = 0, 1
OPPONENTS = ("random", "greedy", "ismcts", "learned")
MAX_SIMULATIONS = 2000
HINT_SIMULATIONS = 500


class MatchError(ValueError):
    """Request that is not possible now. The message never reveals a hidden card."""


@dataclass
class Match:
    """Full match, hidden cards included: an interface must only read `view(match)`.

    The secret fields are left out of `repr`, so that they cannot appear in an error.
    """

    opponent: str
    n_simulations: int
    rules: Rules
    seed: int | str = field(repr=False)
    agent: Agent = field(repr=False)
    state: ChkobbaState = field(repr=False)
    ai_rng: random.Random = field(repr=False)
    round_index: int = 0
    totals: tuple[int, int] = (0, 0)
    # State of the AI's generator before each of its moves, to redo its search afterwards.
    ai_rng_states: dict[int, tuple] = field(default_factory=dict, repr=False)
    # Held while the match changes: an interface may send two requests at the same time.
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)


@dataclass(frozen=True)
class MatchView:
    """Everything the interface may show to the human."""

    obs: Obs
    legal_moves: tuple[Move, ...]  # empty when it is not the human's turn
    totals: tuple[int, int]  # points of the finished rounds
    round_number: int
    round_over: bool
    winner: int | None  # winner of the match, None while it is not over
    seed: int | str | None  # None while the match is not over: it gives every deal


@dataclass(frozen=True)
class SummaryLine:
    """One scoring criterion, with the count and the points of players 0 and 1."""

    name: str
    rule: str
    counts: tuple[str, str]
    points: tuple[int, int]


@dataclass(frozen=True)
class RoundSummary:
    lines: tuple[SummaryLine, ...]
    scores: tuple[int, int]
    leftovers: tuple[Card, ...]  # cards left on the table at the end
    leftovers_owner: int | None


@dataclass(frozen=True)
class MoveVotes:
    """What a search found for one move."""

    move: Move
    visits: int
    mean_reward: float  # between 0 (loss) and 1 (win), from the point of view of its player


@dataclass(frozen=True)
class Analysis:
    """How the AI chose one move. `votes` is empty if it did not search."""

    obs: Obs  # what the AI saw
    human_hand: tuple[Card, ...]  # what it could not see
    chosen: Move
    votes: tuple[MoveVotes, ...]


# --- Course of the match ---


def build_opponent(opponent: str, n_simulations: int) -> Agent:
    if opponent == "random":
        return RandomAgent()
    if opponent == "greedy":
        return GreedyAgent()
    if opponent == "ismcts":
        return ISMCTSAgent(n_simulations)
    if opponent == "learned":
        return LearnedISMCTS(n_simulations)
    raise MatchError(f"Unknown opponent: {opponent}")


def deal_round(seed: int | str, index: int, rules: Rules) -> tuple[ChkobbaState, random.Random]:
    """First position of a round and generator of the AI, with the seeds of `play_match`."""
    name = f"{seed}:{index}"
    state = ChkobbaState.new(random.Random(f"{name}:deal"), index % 2, rules)
    return state, random.Random(f"{name}:p{AI}")


def create_match(
    opponent: str, seed: int | str, n_simulations: int = 1000, rules: Rules = Rules()
) -> Match:
    """New match. The human starts the first round, then the first player alternates."""
    if not 1 <= n_simulations <= MAX_SIMULATIONS:
        raise MatchError(f"The number of simulations must be between 1 and {MAX_SIMULATIONS}")
    agent = build_opponent(opponent, n_simulations)
    state, ai_rng = deal_round(seed, 0, rules)
    return Match(opponent, n_simulations, rules, seed, agent, state, ai_rng)


def view(match: Match) -> MatchView:
    """The match as the human may see it."""
    state = match.state
    human_turn = state.current_player == HUMAN and not state.is_terminal()
    winner = match_winner(match.totals, match.rules)
    return MatchView(
        obs=state.observation(HUMAN),
        # The AI's legal moves would reveal its hand.
        legal_moves=tuple(state.legal_moves()) if human_turn else (),
        totals=match.totals,
        round_number=match.round_index + 1,
        round_over=state.is_terminal(),
        winner=winner,
        seed=None if winner is None else match.seed,
    )


def check_turn(match: Match, player: int) -> None:
    if match.state.is_terminal():
        raise MatchError("The round is over")
    if match.state.current_player != player:
        raise MatchError("It is not this player's turn")


def apply_move(match: Match, move: Move) -> None:
    """Play the move and, at the end of the round, add its points to the totals."""
    match.state.apply(move)
    if match.state.is_terminal():
        scores = match.state.scores()
        match.totals = (match.totals[0] + scores[0], match.totals[1] + scores[1])


def play_human(match: Match, move: Move, move_number: int) -> None:
    """Play the human's move. `move_number` is the number of moves the human saw played.

    A double click sends the same number twice: the second request is refused.
    """
    with match.lock:
        # The turn comes first: otherwise, a refused move would tell what the AI holds.
        check_turn(match, HUMAN)
        if move_number != len(match.state.history):
            raise MatchError("This move was already played")
        if move not in match.state.legal_moves():
            raise MatchError("This move is not allowed")
        apply_move(match, move)


def play_ai(match: Match) -> Move:
    """Let the AI play its move, and return it. Refused if it has already played."""
    with match.lock:
        check_turn(match, AI)
        match.ai_rng_states[len(match.state.history)] = match.ai_rng.getstate()
        move = choose_move(match.agent, match.state, match.ai_rng)
        apply_move(match, move)
        return move


def next_round(match: Match) -> None:
    """Deal the next round of an unfinished match."""
    with match.lock:
        if not match.state.is_terminal():
            raise MatchError("The round is not over")
        if match_winner(match.totals, match.rules) is not None:
            raise MatchError("The match is over")
        match.round_index += 1
        match.state, match.ai_rng = deal_round(match.seed, match.round_index, match.rules)
        match.ai_rng_states = {}


def hint(match: Match, n_simulations: int = HINT_SIMULATIONS) -> Move:
    """Move suggested to the human, from what the human sees only.

    The hint has its own generator: asking for one does not change the AI's moves.
    """
    check_turn(match, HUMAN)
    state = match.state
    rng = random.Random(f"{match.seed}:{match.round_index}:hint:{len(state.history)}")
    return choose_move(LearnedISMCTS(n_simulations), state, rng)


# --- After the round ---


def check_round_over(match: Match) -> None:
    if not match.state.is_terminal():
        raise MatchError("This is only available once the round is over")


def find_leftovers(state: ChkobbaState) -> tuple[Card, ...]:
    """Cards still on the table after the last move, before the last capturer took them."""
    captured = {
        card for move in state.history if move.capture for card in (move.card, *move.capture)
    }
    return tuple(card for card in [*state.piles[0], *state.piles[1], *state.table]
                 if card not in captured)


def round_summary(match: Match) -> RoundSummary:
    """Explain every point of the round that has just ended."""
    check_round_over(match)
    return summarise(match.state)


def summarise(state: ChkobbaState) -> RoundSummary:
    """Explain every point of a finished round, whoever the players are."""
    points = (state.score_details(0), state.score_details(1))
    bermila = [bermila_key(pile) for pile in state.piles]
    texts = {
        "cards": ("Cards", "More than 20 cards", [str(len(pile)) for pile in state.piles]),
        "diamonds": ("Diamonds", "More than 5 diamonds",
                     [str(sum(card.suit == "D" for card in pile)) for pile in state.piles]),
        "haya": ("Haya", "The 7 of diamonds",
                 ["yes" if Card(7, "D") in pile else "no" for pile in state.piles]),
        "bermila": ("Bermila", "Most 7s, then most 6s if tied",
                    [f"7s: {sevens}, 6s: {sixes}" for sevens, sixes in bermila]),
        "chkobbas": ("Chkobba", "1 point each time a capture empties the table",
                     [str(count) for count in state.chkobbas]),
    }
    lines = tuple(
        SummaryLine(name, rule, (counts[0], counts[1]), (points[0][key], points[1][key]))
        for key, (name, rule, counts) in texts.items()
    )
    leftovers = find_leftovers(state)
    owner = state.last_capturer if leftovers else None
    return RoundSummary(lines, state.scores(), leftovers, owner)


def move_votes(root: Node) -> tuple[MoveVotes, ...]:
    """The moves of a finished search, the most visited first."""
    votes = [MoveVotes(n.move, n.visits, n.total / n.visits) for n in root.children]
    return tuple(sorted(votes, key=lambda vote: vote.visits, reverse=True))


def analyse(match: Match, move_index: int) -> Analysis:
    """Redo the AI's search for its move number `move_index` (from 0) of the finished round."""
    check_round_over(match)
    if move_index not in match.ai_rng_states:
        raise MatchError("The AI did not play this move")
    history = match.state.history
    state, rng = deal_round(match.seed, match.round_index, match.rules)
    for move in history[:move_index]:
        state.apply(move)
    obs = state.observation(AI)
    votes: tuple[MoveVotes, ...] = ()
    if isinstance(match.agent, ISMCTSAgent) and len(state.legal_moves()) > 1:
        rng.setstate(match.ai_rng_states[move_index])
        votes = move_votes(match.agent.search(obs, rng))
    return Analysis(obs, tuple(state.hands[HUMAN]), history[move_index], votes)
