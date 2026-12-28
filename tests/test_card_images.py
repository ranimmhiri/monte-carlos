"""Tests of the mapping from cards to their images."""

import pytest

from card_images import CARDS_DIR, card_filename
from game import Card, new_deck


@pytest.mark.parametrize(
    "card, filename",
    [
        (Card(7, "D"), "diamonds_7.svg"),
        (Card(8, "C"), "hearts_8.svg"),  # C is hearts (coeur), not clubs
        (Card(9, "P"), "spades_9.svg"),
        (Card(1, "T"), "clubs_1.svg"),
        (Card(10, "T"), "clubs_10.svg"),
    ],
)
def test_card_filename(card: Card, filename: str) -> None:
    assert card_filename(card) == filename


def test_folder_holds_exactly_the_images_of_the_deck() -> None:
    expected = {
        f"{suit}_{value}.svg"
        for suit in ("hearts", "diamonds", "clubs", "spades")
        for value in range(1, 11)
    }
    assert {card_filename(card) for card in new_deck()} == expected
    assert {path.name for path in CARDS_DIR.glob("*.svg")} == expected
