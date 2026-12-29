"""Background jazz and sound effects, with their switches in the navigation bar.

The browser plays the sounds (`frontend/sound.js`). `frontend/table.js` asks for the effects, so
that they follow the animations of the cards.
"""

import shutil
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
SOUNDS_DIR = ROOT / "layouts" / "sounds"
STATIC_SOUNDS_DIR = ROOT / "static" / "sounds"  # Streamlit serves only `static`
SOUNDS_URL = "app/static/sounds"
SOUNDS = {
    "jazz": "jazz café.mp3",
    "shuffle": "shuffle.mp3",
    "chkobba": "chkkoba.mp3",
    "winner": "winner.mp3",
    "loser": "loser.mp3",
}


@st.cache_resource
def publish_sounds() -> None:
    """Copy the sounds to the served folder, under names that are safe in an address."""
    STATIC_SOUNDS_DIR.mkdir(parents=True, exist_ok=True)
    for name, filename in SOUNDS.items():
        shutil.copyfile(SOUNDS_DIR / filename, STATIC_SOUNDS_DIR / f"{name}.mp3")


_SWITCHES = st.components.v2.component(
    "chkobba_sound",
    html='<div class="switches"></div>',
    css=(ROOT / "frontend" / "sound.css").read_text(encoding="utf-8"),
    js=(ROOT / "frontend" / "sound.js").read_text(encoding="utf-8"),
)


def sound_switches() -> None:
    """The switches of the music and of the effects. Call it once per page."""
    publish_sounds()
    with st.container(key="sound"):
        _SWITCHES(data={name: f"{SOUNDS_URL}/{name}.mp3" for name in SOUNDS}, key="sound_switches")
