"""Layout, colours and buttons shared by the pages."""

from pathlib import Path

import streamlit as st
from streamlit.delta_generator import DeltaGenerator

# Colours of the charts, chosen in the tones of the Chkobba Royale image.
INK, BLUE, RED, GOLD = "#fbe9dc", "#6f8fee", "#e5484d", "#cd9115"
ROOT = Path(__file__).resolve().parent.parent
STYLES = (ROOT / "frontend" / "pages.css", ROOT / "layouts" / "cards" / "card_back.css")


def use_style() -> None:
    """Load the style shared by the pages, and the back of the cards."""
    st.html("<style>" + "".join(path.read_text(encoding="utf-8") for path in STYLES) + "</style>")


def framed_buttons(key: str, **options: object) -> DeltaGenerator:
    """Container whose buttons and links get the gold frame of the Chkobba Royale banner."""
    return st.container(key=f"framed_{key}", **options)


def section(title: str, text: str) -> DeltaGenerator:
    """Write a heading and its text on the left, and return the column on the right."""
    st.space("medium")
    left, right = st.columns([1, 2.1], gap="large")
    left.header(title, anchor=False)  # the link icon could wrap onto a line of its own
    left.markdown(text)
    return right
