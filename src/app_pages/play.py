"""A match against one of the agents."""

import base64
import secrets
import time
from pathlib import Path

import streamlit as st

import match_service as service
import results_data as results
from agent_lab import NAMES
from match_service import AI, HUMAN, Match, MatchError, MatchView
from page_layout import framed_buttons
from table_component import (
    describe_move,
    game_table,
    match_data,
    played_move,
    points_table,
    portrait,
    position_data,
    show_cards,
    show_votes,
    votes_data,
    wait_since,
)

ITEMS = Path(__file__).resolve().parent.parent.parent / "layouts" / "items"
TABLE_KEY = "play_table"
SIMULATIONS = (100, 250, 500, 1000)
SEARCHERS = ("ismcts", "learned")


@st.cache_data
def descriptions() -> dict[str, tuple[str, str]]:
    """How each opponent plays, and what we measured about it."""
    greedy = results.matchup("exploration", "greedy", "random").rate
    ismcts = results.matchup("final", "ismcts", "greedy").rate
    training = results.learning_curve().training_rounds.max()
    return {
        "random": ("Plays any card it is allowed to play.", "Good for a first match."),
        "greedy": ("Takes the best cards it can now, and never thinks ahead.",
                   f"Wins {greedy:.0f}% of its rounds against Random."),
        "ismcts": ("Imagines the hands you could have, then simulates what follows.",
                   f"Wins {ismcts:.0f}% of its rounds against Greedy, with 1,000 simulations."),
        "learned": (f"Same search, but shorter: {training:,} rounds against itself taught it to "
                    "judge a position.",
                    "Level with ISMCTS at 1,000 simulations, but faster."),
    }


def start(opponent: str, simulations: int | None = None) -> None:
    """Start a match, with the simulations of the slider unless they are given."""
    if simulations is None:
        simulations = st.session_state.get("play_simulations", 500)
    # Only the server knows the seed: it gives every deal of the match.
    st.session_state.match = service.create_match(opponent, secrets.token_hex(8), simulations)
    st.session_state.match_count = st.session_state.get("match_count", 0) + 1
    st.session_state.hint = None


def leave() -> None:
    st.session_state.match = None


def play_clicked_move() -> None:
    match: Match = st.session_state.match
    played = played_move(TABLE_KEY)
    moves = service.view(match).legal_moves
    if played is None or not 0 <= played[0] < len(moves):
        return
    try:
        service.play_human(match, moves[played[0]], played[1])
        st.session_state.hint = None
    except MatchError as error:
        st.toast(str(error))


def ask_hint() -> None:
    try:
        st.session_state.hint = service.hint(st.session_state.match)
    except MatchError as error:  # a late click: it is no longer the human's turn
        st.toast(str(error))


def deal_next_round() -> None:
    try:
        service.next_round(st.session_state.match)
    except MatchError:  # a double click: the round is already dealt
        return
    st.session_state.hint = None


def show_opponents() -> None:
    intro, setting, stamp = st.columns([2, 1.3, 0.7], gap="large", vertical_alignment="center")
    with intro:
        st.title("Choose your opponent", anchor=False)
        st.markdown("Four ways to play Chkobba. None of them sees your cards: they know only what "
                    "you know about theirs.")
    with setting:
        st.select_slider(
            "Simulations per move, for the two ISMCTS",
            SIMULATIONS,
            value=500,
            key="play_simulations",
            help="More simulations take more time. ISMCTS gets stronger up to about 1,000.",
        )
    stamp.image(str(ITEMS / "stamp.svg"), width=130, alt="Stamp: The Chkobba Table, Monte Carlo")
    st.space("small")
    for column, name in zip(st.columns(4, gap="medium"), service.OPPONENTS):
        with column, framed_buttons(name, height="stretch", vertical_alignment="distribute"):
            text, measure = descriptions()[name]
            st.html(f'{portrait(name)}<div class="royale opponent">'
                    f"<h3>{NAMES[name]}</h3><p>{text}</p>"
                    f"<p><b>{measure}</b></p></div>")
            st.button("Play", key=f"start_{name}", width="stretch",
                      on_click=start, args=(name,))


def scoreboard(names: tuple[str, str], totals: tuple[int, int], target: int) -> str:
    """The score of the match, with one mark for each point needed to win."""
    rows = "".join(
        f'<div><h4>{name}</h4><b>{total}</b><div class="marks" aria-hidden="true">'
        f'{"<i class=won></i>" * min(total, target)}{"<i></i>" * (target - total)}</div></div>'
        for name, total in zip(names, totals)
    )
    return f'<div class="royale board">{rows}</div>'


def show_scores(match: Match, shown: MatchView) -> None:
    name = NAMES[match.opponent]
    target = match.rules.target_score
    st.html(scoreboard(("You", name), shown.totals, target))
    details = f"Round {shown.round_number}. The first to reach {target} points wins."
    if match.opponent in SEARCHERS:
        details += f" {name} runs {match.n_simulations} simulations per move."
    st.caption(details)
    if shown.winner is not None:
        with framed_buttons("again"):
            st.button("Play again", width="stretch", on_click=start,
                      args=(match.opponent, match.n_simulations))
    elif shown.round_over:
        with framed_buttons("round"):
            st.button("Next round", width="stretch", on_click=deal_next_round)
    else:
        with framed_buttons("quiet_match"):
            st.button("Give me a hint", width="stretch",
                      disabled=not shown.legal_moves, on_click=ask_hint,
                      help="Suggested by Learned ISMCTS, from what you can see only.")
    st.button("New match", width="stretch", on_click=leave)


def show_history(match: Match, shown: MatchView) -> None:
    history = shown.obs.history
    if not history:
        st.caption("The moves will appear here.")
    last_player = 1 - shown.obs.current_player
    for i in range(len(history) - 1, -1, -1):
        # The players alternate, so the parity gives the player of each move.
        player = last_player if (len(history) - 1 - i) % 2 == 0 else 1 - last_player
        who = "You" if player == HUMAN else NAMES[match.opponent]
        st.markdown(f"{i + 1}. **{who}:** {describe_move(history[i])}")


def score_text(scores: tuple[int, int]) -> str:
    """The best score first, on one line thanks to the no-break spaces."""
    return f"{max(scores)}\u00a0to\u00a0{min(scores)}"


def round_title(scores: tuple[int, int], name: str) -> str:
    mine, theirs = scores
    if mine == theirs:
        return f"This round is a draw, {score_text(scores)}"
    if mine > theirs:
        return f"You win this round, {score_text(scores)}"
    return f"{name} wins this round, {score_text(scores)}"


def show_finale(match: Match, shown: MatchView) -> None:
    """The end of the match, over the empty table."""
    if shown.winner == HUMAN:
        picture, winner = "win.svg", "You win"
        words = ("<h2>Royal Flush? Nah. <em>Royal Chkobba!</em></h2>"
                 "<p>The crown is yours. The opponent is crying.</p>")
        alt = "A golden trophy, and a card in tears next to it"
    else:
        picture, winner = "lose.svg", f"{NAMES[match.opponent]} wins"
        words = "<h2>Better luck next shuffle, <em>Your Majesty.</em></h2>"
        alt = "The 7 of diamonds, sad, with its crown slipping off"
    image = base64.b64encode((ITEMS / picture).read_bytes()).decode()
    with st.container(key="finale"):
        st.html(f'<div class="royale finale"><img src="data:image/svg+xml;base64,{image}" '
                f'alt="{alt}"><div>{words}<p class="total">{winner} the match, '
                f"{score_text(shown.totals)}.</p></div></div>")


def show_summary(match: Match, shown: MatchView) -> None:
    summary = service.round_summary(match)
    name = NAMES[match.opponent]
    st.space("small")
    sheet, words = st.columns([1.7, 1], gap="large", vertical_alignment="center")
    with sheet:
        points_table(summary, "You", name)
    with words:
        st.header(round_title(summary.scores, name), anchor=False)
        st.markdown("Each golden cell is a point.")
        if summary.leftovers_owner is not None:
            owner = "You" if summary.leftovers_owner == HUMAN else name
            st.markdown(f"**{owner}** captured last, and took the cards left on the table:")
            show_cards(list(summary.leftovers), width=52)
        if shown.winner is not None:
            st.caption(f"Seed of this match: {shown.seed}. It gives the same deals again.")
    if match.opponent in SEARCHERS:
        show_analysis(match, shown)


def show_analysis(match: Match, shown: MatchView) -> None:
    """Redo one search of the AI. Its cards are no longer secret: the round is over."""
    name = NAMES[match.opponent]
    history = shown.obs.history
    st.space("medium")
    title, choice = st.columns([1, 1.2], gap="large", vertical_alignment="bottom")
    title.header(f"What was {name} thinking?")
    title.markdown("The round is over, so its cards are no longer secret.")
    game = f"{st.session_state.match_count}:{shown.round_number}"
    index = choice.selectbox(
        "Choose one of its moves",
        sorted(match.ai_rng_states),
        format_func=lambda i: f"Move {i + 1}: {describe_move(history[i])}",
        key=f"analysis_{game}",
    )
    analysis = service.analyse(match, index)
    search_id = f"{game}:{index}"
    seen, thought = st.columns([1.3, 1], gap="large")
    with seen:
        game_table(position_data(analysis.obs, search_id, name, "You"), "analysis_table")
    with thought:
        if analysis.votes:
            show_votes(votes_data(search_id, analysis.votes, analysis.chosen), "play_votes")
        else:
            st.markdown("Only one move was possible, so it did not search.")
        st.markdown("It could not see your hand:")
        show_cards(list(analysis.human_hand), width=60)


def let_ai_play(match: Match, shown: MatchView) -> None:
    """Play the AI's move, leaving enough time to see the previous one."""
    history = shown.obs.history
    pause = 0.8 if not history else 1.7 if history[-1].capture else 1.0
    start_time = time.perf_counter()
    try:
        service.play_ai(match)
    except MatchError:  # another run of the page has just played it
        return
    wait_since(start_time, pause)


match: Match | None = st.session_state.get("match")
if match is None:
    show_opponents()
    st.stop()

with match.lock:  # an earlier run of the page may still be playing the AI's move
    pass
shown = service.view(match)
table_column, side_column = st.columns([4, 1], gap="medium")
with table_column.container(key="match_table"):
    data = match_data(shown, str(st.session_state.match_count), NAMES[match.opponent],
                      st.session_state.hint)
    game_table(data, TABLE_KEY, play_clicked_move)
    if shown.winner is not None:
        show_finale(match, shown)
with side_column:
    show_scores(match, shown)
    with st.expander("Moves of the round"):
        show_history(match, shown)

if shown.round_over:
    show_summary(match, shown)
elif not shown.legal_moves:
    let_ai_play(match, shown)
    st.rerun()
