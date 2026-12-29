"""Streamlit app: explains Chkobba, plays it and shows how the agents think."""

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT / "src") not in sys.path:  # Streamlit runs this file again at every click
    sys.path.insert(0, str(ROOT / "src"))

from page_layout import use_style  # noqa: E402
from sound_component import sound_switches  # noqa: E402

CROWN = str(ROOT / "layouts" / "items" / "crown.svg")

st.set_page_config(page_title="Chkobba Royale", page_icon=CROWN, layout="wide")
st.logo(CROWN, size="large")
use_style()
sound_switches()

page = st.navigation(
    [
        st.Page(
            "src/app_pages/rules.py",
            title="Rules",
            default=True,
            help="Chkobba explained in two minutes, with a table to try the captures.",
        ),
        st.Page(
            "src/app_pages/play.py",
            title="Play",
            help="A full match against one of the agents, with hints and explained scores.",
        ),
        st.Page(
            "src/app_pages/mind.py",
            title="Inside the AI's mind",
            url_path="mind",
            help="One decision of an agent, step by step: worlds, simulations and votes.",
        ),
        st.Page(
            "src/app_pages/duel.py",
            title="Agent duel",
            url_path="duel",
            help="Two agents play a round card by card, with every hand visible.",
        ),
        st.Page(
            "src/app_pages/results.py",
            title="Results",
            url_path="results",
            help="What the experiments show, including the cost of hidden cards.",
        ),
    ],
    position="top",
)
page.run()
