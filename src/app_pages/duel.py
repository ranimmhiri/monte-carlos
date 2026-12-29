"""Two agents play a round against each other, with every hand visible."""

import secrets
import time

import streamlit as st

from agent_lab import NAMES, SEARCHERS, Duel, create_duel, play_next
from match_service import summarise
from page_layout import BLUE, framed_buttons
from table_component import (
    describe_move,
    duel_data,
    game_table,
    last_player,
    points_table,
    portrait,
    show_votes,
    votes_data,
    wait_since,
)
from value import ValueFunction

SIMULATIONS = (100, 250, 500, 1000)
WITHOUT_SEARCH = {
    "random": "Random does not think: it picks any legal move.",
    "greedy": "Greedy does not search: it takes the best immediate gain.",
}


@st.cache_resource
def learned_value() -> ValueFunction:
    """The trained function. It is only read, so all the visitors can share it."""
    return ValueFunction.load()


def new_duel() -> None:
    state = st.session_state
    state.duel_count = state.get("duel_count", 0) + 1
    state.duel_auto = False
    state.duel = create_duel(
        state.get("duel_bottom", "ismcts"),
        state.get("duel_top", "omniscient"),
        secrets.token_hex(8),
        state.get("duel_simulations", 250),
        first_player=state.duel_count % 2,
    )


def next_card() -> None:
    duel: Duel = st.session_state.duel
    seen = len(duel.state.history)
    if not duel.state.is_terminal():
        play_next(duel, learned_value(), seen)


def play_to_the_end() -> None:
    while not st.session_state.duel.state.is_terminal():
        next_card()


def show_settings() -> None:
    """The two players, face to face."""
    bottom_name, top_name = st.session_state.duel.names
    names = list(NAMES)
    bottom, versus, top = st.columns([1, 0.16, 1], gap="small", vertical_alignment="center")
    with bottom:
        st.html(portrait(bottom_name, "small"))
        st.selectbox("At the bottom", names, index=names.index("ismcts"),
                     format_func=NAMES.get, key="duel_bottom", on_change=new_duel)
    versus.html('<div class="royale versus">v</div>')
    with top:
        st.html(portrait(top_name, "small"))
        st.selectbox("At the top", names, index=names.index("omniscient"),
                     format_func=NAMES.get, key="duel_top", on_change=new_duel)


def show_buttons(over: bool) -> bool:
    """The controls. The answer tells whether the agents play automatically."""
    with st.container(horizontal=True, vertical_alignment="center"):
        with framed_buttons("duel", width="content"):
            if over:
                st.button("New round", on_click=new_duel, key="duel_new")
            else:
                st.button("Next card", on_click=next_card, key="duel_next")
        automatic = st.toggle("Play automatically", key="duel_auto", disabled=over)
        st.button("Go to the end", disabled=over,
                  on_click=play_to_the_end, key="duel_end")
        if not over:
            st.button("New round", on_click=new_duel, key="duel_new")
    return automatic


def show_last_move(duel: Duel) -> None:
    """The last move, and the votes behind it."""
    if not duel.votes:
        st.markdown("Press **Next card** to see each agent think.")
        return
    name = duel.names[last_player(duel)]
    move, votes = duel.state.history[-1], duel.votes[-1]
    st.markdown(f"**{NAMES[name]}:** {describe_move(move)}")
    if votes:
        search_id = f"{st.session_state.duel_count}:{len(duel.votes)}"
        show_votes(votes_data(search_id, votes, move), "duel_votes")
    elif name in SEARCHERS:
        st.caption("Only one move was possible, so there was nothing to search.")
    else:
        st.caption(WITHOUT_SEARCH[name])


def balance(duel: Duel) -> str:
    """Who is ahead, as a bar shared by the two players."""
    bottom, top = (NAMES[name] for name in duel.names)
    share = round(100 * duel.estimates[-1])
    return (f'<div class="royale balance"><div><span>{bottom} <b>{share}%</b></span>'
            f"<span><b>{100 - share}%</b> {top}</span></div>"
            f'<i style="--share:{share}%"></i></div>')


def show_estimates(duel: Duel) -> None:
    """The learned value function after each move, from the point of view of the bottom player."""
    bottom = NAMES[duel.names[0]]
    points = [[move, round(100 * value, 1)] for move, value in enumerate(duel.estimates)]
    st.echarts_chart(
        {
            "tooltip": {"trigger": "axis", "axisPointer": {"label": {"precision": 0}}},
            "grid": {"left": 4, "right": 14, "top": 12, "bottom": 4},
            "xAxis": {"type": "value", "min": 0, "max": 36, "interval": 6,
                      "name": "Cards played", "nameLocation": "middle", "nameGap": 26,
                      "splitLine": {"show": False}},
            "yAxis": {"type": "value", "min": 0, "max": 100, "interval": 25,
                      "axisLabel": {"formatter": "{value}%"}},
            "series": [{
                "type": "line", "name": bottom, "color": BLUE, "data": points, "showSymbol": False,
                "lineStyle": {"width": 2.5}, "areaStyle": {"opacity": 0.15, "origin": 50},
                "markLine": {"silent": True, "symbol": "none", "label": {"show": False},
                             "data": [{"yAxis": 50}]},
            }],
        },
        height=210,
        key="duel_estimates",
        alt=f"Expected result of {bottom} after each card, now {points[-1][1]:.0f}%",
    )


def show_result(duel: Duel) -> None:
    summary = summarise(duel.state)
    names = (NAMES[duel.names[0]], NAMES[duel.names[1]])
    mine, theirs = summary.scores
    if mine == theirs:
        title = f"A draw, {mine} to {theirs}"
    else:
        title = f"{names[mine < theirs]} wins the round, {max(mine, theirs)} to {min(mine, theirs)}"
    st.space("small")
    st.html(f'<div class="royale verdict">{title}</div>')
    if names[0] == names[1]:
        names = (f"{names[0]} (bottom)", f"{names[1]} (top)")
    sheet, words = st.columns([1.7, 1], gap="large", vertical_alignment="center")
    with sheet:
        points_table(summary, *names)
    with words:
        st.subheader("Luck or talent?", anchor=False)
        st.markdown("Each golden cell is a point. But one round depends a lot on the luck of the "
                    "cards: only many rounds can compare two agents.")
        with framed_buttons("results"):
            st.page_link("src/app_pages/results.py", label="See hundreds of rounds")


if "duel" not in st.session_state:
    new_duel()
duel: Duel = st.session_state.duel
with duel.lock:  # an earlier run of the page may still be playing a card
    pass
over = duel.state.is_terminal()

title, settings = st.columns([1, 1.3], gap="large", vertical_alignment="center")
with title:
    st.title("Agent duel", anchor=False)
    st.markdown("Two agents play a round and you see every hand. They do not see each other's, "
                "except Omniscient, which knows all the cards, even the deck.")
with settings:
    show_settings()

buttons, simulations = st.columns([1.7, 1], gap="large", vertical_alignment="center")
with buttons:
    automatic = show_buttons(over)
simulations.select_slider("Simulations per move, the same for both", SIMULATIONS,
                          value=250, key="duel_simulations", on_change=new_duel)

start_time = time.perf_counter()
table_column, side_column = st.columns([1.7, 1], gap="large")
with table_column:
    game_table(duel_data(duel, f"duel-{st.session_state.duel_count}"), "duel_table")
with side_column:
    st.subheader("Who is ahead?", anchor=False)
    st.html(balance(duel))
    st.subheader("Last decision", anchor=False)
    show_last_move(duel)
    show_estimates(duel)
    st.caption(f"Expected result of {NAMES[duel.names[0]]} after each card, according to the "
               "value function learned by self-play. It uses public information only, like the "
               "cards already won.")

if over:
    show_result(duel)
elif automatic:
    captured = bool(duel.state.history) and bool(duel.state.history[-1].capture)
    wait_since(start_time, 1.9 if captured else 1.3)
    next_card()
    st.rerun()
