"""Images of the cards, for the interfaces."""

from pathlib import Path

from game import Card

CARDS_DIR = Path(__file__).resolve().parent.parent / "layouts" / "cards"
# The suit codes come from the French names: carreau, coeur, pique, trèfle.
SUIT_NAMES = {"D": "diamonds", "C": "hearts", "P": "spades", "T": "clubs"}


def card_filename(card: Card) -> str:
    """Name of the image of `card` in `CARDS_DIR`."""
    return f"{SUIT_NAMES[card.suit]}_{card.rank}.svg"
