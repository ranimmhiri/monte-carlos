"""One decision of an agent, step by step: hidden cards, imagined worlds, simulations, votes."""

import streamlit as st

from agent_lab import NAMES, Branch, Insight, example_position, explain_move
from game import Move
from page_layout import BLUE, INK, RED, framed_buttons, section
from table_component import (
    card_image,
    card_label,
    describe_move,
    game_table,
    insight_data,
    position_data,
    short_move,
    show_cards,
    show_votes,
)

SIMULATIONS = (100, 250, 500, 1000)
MOVE_COLORS = (BLUE, RED)  # moves of the agent, moves of its opponent


@st.cache_data(max_entries=40, show_spinner="The agent is thinking...")
def search_in_detail(number: int, name: str, n_simulations: int) -> Insight:
    return explain_move(example_position(number), name, n_simulations, f"demo:{number}")


def next_position() -> None:
    st.session_state.mind_position = st.session_state.get("mind_position", 0) + 1


def tree_node(branch: Branch, agent: int) -> dict[str, object]:
    """A branch in the format of the chart. The size of a point follows its visits."""
    label = "Now" if branch.move is None else short_move(branch.move)
    color = MOVE_COLORS[0 if branch.player == agent else 1]
    return {
        "name": f"{label}  ({branch.visits})",
        "symbolSize": 8 + 2.2 * branch.visits**0.5,
        "itemStyle": {"color": INK if branch.move is None else color, "borderWidth": 0},
        "children": [tree_node(child, agent) for child in branch.children],
    }


def show_tree(insight: Insight, index: int) -> None:
    tree = insight.worlds[index].tree
    leaves = sum(max(1, len(child.children)) for child in tree.children)
    st.echarts_chart(
        {
            "tooltip": {"show": False},
            "series": [{
                "type": "tree",
                "data": [tree_node(tree, insight.obs.player)],
                "left": 60, "right": 190, "top": 10, "bottom": 10,
                "symbol": "circle",
                "initialTreeDepth": -1,
                "expandAndCollapse": False,
                "lineStyle": {"color": "#7d6a99", "width": 1.5},
                "label": {"position": "top", "color": INK, "fontSize": 13, "distance": 8},
                "leaves": {"label": {"position": "right", "align": "left"}},
            }],
        },
        height=90 + 42 * leaves,
        key="mind_tree",
        alt=f"Search tree of world {index + 1}: {len(tree.children)} moves and the replies tried",
    )


def funnel(insight: Insight, simulations: int) -> str:
    """The whole decision in four numbers, from the possible hands to the card played."""
    steps = (
        (f"{insight.n_possible_hands:,}", "hands the opponent could hold"),
        (f"{len(insight.worlds)}", "hands the agent imagines"),
        (f"{simulations:,}", "simulations, shared between them"),
        ("1", "card played"),
    )
    items = "".join(f"<li><b>{number}</b><span>{text}</span></li>" for number, text in steps)
    return f'<ol class="royale funnel">{items}</ol>'


def decision(move: Move) -> str:
    """The move chosen, drawn with its cards."""
    taken = "".join(map(card_image, sorted(move.capture)))
    after = f"<span>and takes</span>{taken}" if taken else "<span>and leaves it on the table</span>"
    return (f'<div class="royale decision"><span>It plays</span>{card_image(move.card)}'
            f"{after}</div>")


def show_truth(insight: Insight, name: str) -> None:
    guessed = sum(world.opponent_hand == insight.real_hand for world in insight.worlds)
    times = {0: "None of the imagined worlds", 1: "One of the imagined worlds"}
    held, omniscient = st.columns(2, gap="large")
    with held:
        st.markdown("The opponent really held:")
        show_cards(list(insight.real_hand), width=84)
        st.caption(f"{times.get(guessed, f'{guessed} of the imagined worlds')} had exactly "
                   f"this hand, out of {len(insight.worlds)}.")
    with omniscient:
        st.markdown("The Omniscient agent sees every card, and plays:")
        st.subheader(describe_move(insight.omniscient_move))
        if insight.omniscient_move == insight.chosen:
            st.markdown(f"The same move as {name}. In this position, guessing was enough.")
        else:
            st.markdown(f"{name} chose another move: {describe_move(insight.chosen)}.")
    st.markdown("One position proves nothing. The project repeats the comparison over hundreds "
                "of rounds.")
    with framed_buttons("cost"):
        st.page_link("src/app_pages/results.py", label="See what hidden cards cost")


position = st.session_state.get("mind_position", 0)
intro, table = st.columns([1, 1.5], gap="large")
with intro:
    st.title("Inside the AI's mind", anchor=False)
    st.markdown("One decision, from what the agent sees to the card it plays. Everything here is "
                "computed now, by the agent you can play against.")
    agent = st.segmented_control(
        "Agent", ("ismcts", "learned"), default="ismcts", required=True,
        format_func=NAMES.get, key="mind_agent",
    )
    simulations = st.segmented_control(
        "Simulations", SIMULATIONS, default=500, required=True, key="mind_simulations",
    )
    with framed_buttons("quiet_position"):
        st.button("Another position", key="mind_next", on_click=next_position)

insight = search_in_detail(position, agent, simulations)
name = NAMES[agent]
obs = insight.obs
n_worlds = len(insight.worlds)
with table:
    game_table(position_data(obs, f"mind-{position}", name, "Opponent"), "mind_table")

st.space("small")
st.markdown(f"After {len(obs.history)} cards, {name} knows which ones are still hidden, but not "
            "where they are. This is how it decides:")
st.html(funnel(insight, simulations))

ending = "plays on at random to the end of the round. A win counts 1, a draw 0.5, a loss 0."
if agent == "learned":
    ending = ("plays 4 random moves, then asks what it learned from its training: who is winning "
              "here?")
with section(
    "Imagining and voting",
    f"It cannot try every hand, so it deals the hidden cards at random, {n_worlds} times.\n\n"
    f"In each of these worlds it runs {simulations // n_worlds} simulations: it tries a move, "
    f"then {ending}\n\n"
    "Moves that do well are tried more often, so each simulation is a vote. The move with the "
    "most votes is played.",
):
    show_votes(insight_data(f"{position}:{agent}:{simulations}", insight), "mind_votes")
    st.html(decision(insight.chosen))
    st.caption("*Expected* is the average result of the simulations of a move: 100% is a sure "
               f"win. This decision took {1000 * insight.seconds:,.0f} ms on the computer "
               "running the app.")

with section(
    "Exploring one world",
    "In each world, the agent grows a tree: its own moves in blue, then the opponent's replies "
    "in red. The number is how many simulations went through a move.\n\n"
    "Only the 3 most tried replies are drawn. The real tree goes deeper.",
):
    world = st.selectbox(
        "World", range(n_worlds), key="mind_world",
        format_func=lambda i: f"World {i + 1}: the opponent holds "
                              + ", ".join(map(card_label, insight.worlds[i].opponent_hand)),
    )
    show_tree(insight, world)

with section(
    "Revealing the truth",
    "The agent never sees this part. Was its guess any good?",
):
    if st.toggle("Turn the hidden cards over", key="mind_truth"):
        show_truth(insight, name)
    else:
        show_cards([None] * obs.opponent_hand_size, width=84)
