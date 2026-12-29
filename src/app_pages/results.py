"""What the experiments show. Every number comes from `results_data.py`."""

import pandas as pd
import streamlit as st

import results_data as results
from agent_lab import NAMES
from page_layout import BLUE, GOLD, INK, RED, framed_buttons, section
from table_component import portrait

# One colour per agent, on the whole page.
COLORS = {"ismcts": BLUE, "omniscient": RED, "learned": GOLD}
SEARCHERS = tuple(COLORS)
PERCENT = {"formatter": "{value}%"}


@st.cache_data
def load_all() -> dict[str, object]:
    """Read the result files once: they do not change while the app runs."""
    return {
        "against_greedy": results.against_greedy(),
        "cost": results.cost_of_hidden_cards(),
        "final": results.matchups("final"),
        "sweep": results.simulations_sweep(),
        "times": results.time_per_move(),
        "speed": results.speed_ratio(),
        "curve": results.learning_curve(),
        "leads": results.value_of_leads(),
    }


def interval_chart(table: pd.DataFrame) -> None:
    """One point per agent, with its 95% interval."""
    st.echarts_chart(
        {
            "tooltip": {"formatter": "{b}"},
            "grid": {"left": 4, "right": 24, "top": 24, "bottom": 4},
            "xAxis": {"type": "value", "min": 40, "max": 100, "axisLabel": PERCENT,
                      "name": "Rounds won against Greedy", "nameLocation": "middle",
                      "nameGap": 28},
            "yAxis": {"type": "category", "data": table.name.tolist(),
                      "axisLabel": {"fontSize": 14, "color": INK}},
            "series": [
                {
                    "type": "lines",
                    "coordinateSystem": "cartesian2d",
                    "silent": True,
                    "data": [
                        {"coords": [[row.low, row.name_], [row.high, row.name_]],
                         "lineStyle": {"color": COLORS[row.agent], "width": 5, "opacity": 0.35}}
                        for row in table.rename(columns={"name": "name_"}).itertuples()
                    ],
                },
                {
                    "type": "scatter",
                    "symbolSize": 17,
                    "data": [
                        {"name": f"{row.name_}: {row.rate:.0f}% "
                                 f"(95% interval: {row.low:.0f}% to {row.high:.0f}%)",
                         "value": [row.rate, row.name_],
                         "itemStyle": {"color": COLORS[row.agent], "opacity": 1},
                         "label": {"show": True, "position": "top", "color": INK, "fontSize": 15,
                                   "formatter": f"{row.rate:.0f}%"}}
                        for row in table.rename(columns={"name": "name_"}).itertuples()
                    ],
                },
            ],
        },
        height=230,
        alt="Rounds won against Greedy: "
            + ", ".join(f"{row.agent} {row.rate:.0f}%" for row in table.itertuples()),
    )


def matchup_chart(table: pd.DataFrame) -> None:
    """Won, drawn and lost rounds of every final match."""
    source = pd.DataFrame({
        "match": [f"{NAMES[a]} v {NAMES[b]}" for a, b in zip(table.agent, table.opponent)],
        "Won": table.won, "Drawn": table.drawn, "Lost": table.lost,
    })[::-1]
    colors = {"Won": BLUE, "Drawn": "#54639c", "Lost": "#3a2f50"}
    st.echarts_chart(
        {
            "legend": {"top": 0},
            "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
            "grid": {"left": 4, "right": 20, "top": 36, "bottom": 4},
            "dataset": {"source": source},
            "xAxis": {"type": "value", "max": int(table.rounds.max())},
            "yAxis": {"type": "category", "axisLabel": {"color": INK}},
            "series": [
                {"type": "bar", "stack": "rounds", "name": name, "barWidth": 20, "color": color,
                 "encode": {"x": name, "y": "match"},
                 "itemStyle": {"borderColor": "#1a1424", "borderWidth": 1},
                 "label": {"show": True, "color": "#1a1424" if name == "Won" else INK}}
                for name, color in colors.items()
            ],
        },
        height=80 + 40 * len(table),
        alt="Rounds won, drawn and lost by the first agent of each final match",
    )


def sweep_chart(sweep: pd.DataFrame) -> None:
    """Win rate by number of simulations, with the 95% intervals as bands."""
    band = {"type": "line", "stackStrategy": "all", "showSymbol": False, "silent": True,
            "lineStyle": {"width": 0}, "tooltip": {"show": False}}
    series = []
    for agent in SEARCHERS:
        common = {"name": NAMES[agent], "color": COLORS[agent]}
        series += [
            {**band, **common, "stack": agent,
             "encode": {"x": "simulations", "y": f"{agent}_low"}},
            {**band, **common, "stack": agent, "areaStyle": {"opacity": 0.13},
             "encode": {"x": "simulations", "y": f"{agent}_width"}},
            {**common, "type": "line", "symbol": "circle", "symbolSize": 9,
             "lineStyle": {"width": 2.5},
             "encode": {"x": "simulations", "y": f"{agent}_rate", "tooltip": [f"{agent}_rate"]}},
        ]
    st.echarts_chart(
        {
            "legend": {"top": 0},
            "tooltip": {"trigger": "axis"},
            "grid": {"left": 4, "right": 16, "top": 40, "bottom": 4},
            "dataset": {"source": sweep.round(1)},
            "xAxis": {"type": "category", "name": "Simulations per move",
                      "nameLocation": "middle", "nameGap": 28},
            "yAxis": {"type": "value", "min": 30, "max": 100, "axisLabel": PERCENT},
            "series": series,
        },
        height=360,
        alt="Rounds won against Greedy by number of simulations: Omniscient is far above the "
            "two agents that do not see the cards",
    )


def time_chart(times: pd.DataFrame) -> None:
    st.echarts_chart(
        {
            "legend": {"top": 0},
            "tooltip": {"trigger": "axis"},
            "grid": {"left": 4, "right": 16, "top": 40, "bottom": 4},
            "dataset": {"source": times.round()},
            "xAxis": {"type": "category", "name": "Simulations per move",
                      "nameLocation": "middle", "nameGap": 28},
            "yAxis": {"type": "value", "axisLabel": {"formatter": "{value} ms"}},
            "series": [
                {"type": "line", "name": NAMES[agent], "color": COLORS[agent], "symbol": "circle",
                 "symbolSize": 9, "lineStyle": {"width": 2.5},
                 "encode": {"x": "simulations", "y": agent}}
                for agent in SEARCHERS
            ],
        },
        height=360,
        alt="Time per move by number of simulations: Learned ISMCTS is the fastest",
    )


def learning_chart(curve: pd.DataFrame) -> None:
    st.echarts_chart(
        {
            "tooltip": {"trigger": "axis"},
            "grid": {"left": 4, "right": 24, "top": 16, "bottom": 4},
            "dataset": {"source": curve.round(4)},
            "xAxis": {"type": "value", "name": "Rounds played against itself",
                      "nameLocation": "middle", "nameGap": 28, "splitLine": {"show": False}},
            "yAxis": {"type": "value", "min": 0.14, "max": 0.22},
            "series": [{"type": "line", "name": "Error", "color": COLORS["learned"],
                        "symbolSize": 7, "lineStyle": {"width": 2.5},
                        "encode": {"x": "training_rounds", "y": "validation_mse"}}],
        },
        height=300,
        alt="The prediction error falls quickly in the first 1,000 rounds, then slowly",
    )


def leads_chart(leads: pd.DataFrame) -> None:
    st.echarts_chart(
        {
            "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
            "grid": {"left": 4, "right": 50, "top": 16, "bottom": 4},
            "dataset": {"source": leads.round(1)},
            "xAxis": {"type": "value", "min": 50, "max": 75, "axisLabel": PERCENT,
                      "name": "Expected result (50% = level)", "nameLocation": "middle",
                      "nameGap": 28},
            "yAxis": {"type": "category", "axisLabel": {"color": INK}},
            "series": [{"type": "bar", "name": "Expected result", "color": COLORS["learned"],
                        "barWidth": 16, "encode": {"x": "expected", "y": "lead"},
                        "label": {"show": True, "position": "right", "color": INK,
                                  "formatter": "{@expected}%"}}],
        },
        height=300,
        alt="A chkobba and the 7 of diamonds are the advantages worth the most",
    )


def cost_picture(rates: pd.Series) -> str:
    """The same search with the cards face up, then face down."""
    sides = "".join(
        f'<div>{portrait(name)}<b>{rates[name]:.0f}%</b><h4>{NAMES[name]}</h4><p>{text}</p></div>'
        for name, text in (("omniscient", "sees every card"),
                           ("ismcts", "has to imagine them"))
    )
    return f'<div class="royale cost">{sides}</div>'


data = load_all()
greedy = data["against_greedy"].set_index("agent")
gap, low, high = data["cost"]
final = data["final"]
duel = final[(final.agent == "learned") & (final.opponent == "ismcts")].iloc[0]
direct = final[(final.agent == "ismcts") & (final.opponent == "omniscient")].iloc[0]

answer, picture = st.columns([1, 1.1], gap="large", vertical_alignment="center")
with answer:
    st.title(f"Hidden cards cost {gap:.0f} points", anchor=False)
    st.markdown(
        f"Omniscient sees every card and wins {greedy.rate['omniscient']:.0f}% of its rounds "
        f"against Greedy. ISMCTS uses the same search, but has to imagine the hidden cards: it "
        f"wins {greedy.rate['ismcts']:.0f}%. When the two meet, ISMCTS wins only "
        f"{direct.rate:.0f}%."
    )
    st.caption(
        f"Both played the same {greedy.rounds['ismcts']} deals with 1,000 simulations per move. "
        f"The 95% interval of the cost is {low:.0f} to {high:.0f} points. A draw is not a win."
    )
picture.html(cost_picture(greedy.rate))

with section(
    "The gap is not luck",
    "Each point is a measure, and the line around it is its 95% interval: where the real value "
    "most likely is.\n\nThe interval of Omniscient is far from the two others.",
):
    interval_chart(data["against_greedy"])

with section(
    "Omniscient wins every match it plays",
    f"Each line is a match of {duel.rounds} rounds, counted for the agent named first.",
):
    matchup_chart(final)

with section(
    "Thinking longer does not replace the cards",
    "More simulations help ISMCTS up to about 1,000. But with only 50, Omniscient already wins "
    "more than ISMCTS with 2,000.",
):
    sweep_chart(data["sweep"])
    st.caption("Rounds won against Greedy, 200 rounds per point, on other deals than above. The "
               "bands are the 95% intervals: where they overlap a lot, the gap may be luck.")

with section(
    "Learning made it faster, not stronger",
    f"Learned ISMCTS played {data['curve'].training_rounds.max():,} rounds against itself to learn "
    "who is winning. So it can stop a simulation after 4 moves instead of playing to the end.\n\n"
    f"Against ISMCTS, with 1,000 simulations each: {duel.won} won, {duel.drawn} drawn, "
    f"{duel.lost} lost. The two are level, but it thinks **{data['speed']:.1f} times faster**.",
):
    time_chart(data["times"])
    st.caption("Average time per move, measured on one idle computer.")

with section(
    "It learned to love a chkobba",
    "What it expects in the middle of a round, for a player with this single advantage and "
    "everything else equal. We chose what it looks at; it learned how much each thing matters.",
):
    leads_chart(data["leads"])

with section(
    "It learned most of it in 1,000 rounds",
    "It trained on many more, but the curve is almost flat after the first 1,000.",
):
    learning_chart(data["curve"])
    st.caption("Mean squared error of its predictions, on rounds it never saw. Lower is better. "
               "The axis does not start at 0.")

with section(
    "Your turn to measure",
    "Now that you know the numbers, see the agents at work.",
):
    links = (("src/app_pages/play.py", "Play against them"),
             ("src/app_pages/mind.py", "See how one thinks"),
             ("src/app_pages/duel.py", "Watch a duel"))
    for column, (page, label) in zip(st.columns(3), links):
        with column, framed_buttons(f"next_{label}"):
            st.page_link(page, label=label, width="stretch")
