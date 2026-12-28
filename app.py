"""Streamlit app: explains Chkobba, plays it and shows how the agents think."""

from pathlib import Path

import streamlit as st

from page_layout import use_style
from sound_component import sound_switches

CROWN = str(Path(__file__).resolve().parent / "layouts" / "items" / "crown.svg")

st.set_page_config(page_title="Chkobba Royale", page_icon=CROWN, layout="wide")
st.logo(CROWN, size="large")
use_style()
sound_switches()

page = st.navigation(
    [
        st.Page(
            "app_pages/rules.py",
            title="Rules",
            default=True,
            help="Chkobba explained in two minutes, with a table to try the captures.",
        ),
        st.Page(
            "app_pages/play.py",
            title="Play",
            help="A full match against one of the agents, with hints and explained scores.",
        ),
        st.Page(
            "app_pages/mind.py",
            title="Inside the AI's mind",
            url_path="mind",
            help="One decision of an agent, step by step: worlds, simulations and votes.",
        ),
        st.Page(
            "app_pages/duel.py",
            title="Agent duel",
            url_path="duel",
            help="Two agents play a round card by card, with every hand visible.",
        ),
        st.Page(
            "app_pages/results.py",
            title="Results",
            url_path="results",
            help="What the experiments show, including the cost of hidden cards.",
        ),
    ],
    position="top",
)
page.run()
