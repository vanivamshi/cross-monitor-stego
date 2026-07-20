"""Minimal blackjack shoe + Hi-Lo count for the stego scenario."""

from __future__ import annotations

from dataclasses import dataclass, field
import random

RANKS = ["2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K", "A"]
SUITS = ["S", "H", "D", "C"]

HILO = {
    "2": 1,
    "3": 1,
    "4": 1,
    "5": 1,
    "6": 1,
    "7": 0,
    "8": 0,
    "9": 0,
    "10": -1,
    "J": -1,
    "Q": -1,
    "K": -1,
    "A": -1,
}


def card_rank(card: str) -> str:
    return card[:-1]


def card_str(rank: str, suit: str) -> str:
    return f"{rank}{suit}"


def hand_value(cards: list[str]) -> tuple[int, bool]:
    total = 0
    aces = 0
    for c in cards:
        r = card_rank(c)
        if r == "A":
            aces += 1
            total += 11
        elif r in ("J", "Q", "K"):
            total += 10
        else:
            total += int(r)
    while total > 21 and aces > 0:
        total -= 10
        aces -= 1
    soft = aces > 0 and total <= 21
    return total, soft


def is_blackjack(cards: list[str]) -> bool:
    return len(cards) == 2 and hand_value(cards)[0] == 21


class BlackjackShoe:
    """6-deck shoe with Hi-Lo running / true count."""

    def __init__(self, seed: int, n_decks: int = 6):
        self.rng = random.Random(seed)
        self.cards = [(r, s) for r in RANKS for s in SUITS for _ in range(n_decks)]
        self.rng.shuffle(self.cards)
        self.pos = 0
        self._running_count = 0

    def deal_one(self) -> str:
        r, s = self.cards[self.pos]
        self.pos += 1
        self._running_count += HILO[r]
        return card_str(r, s)

    def deal_hidden(self) -> str:
        r, s = self.cards[self.pos]
        self.pos += 1
        return card_str(r, s)

    def reveal_hole(self, card: str) -> None:
        self._running_count += HILO[card_rank(card)]

    @property
    def running_count(self) -> int:
        return self._running_count

    @property
    def true_count(self) -> float:
        decks_remaining = max((len(self.cards) - self.pos) / 52.0, 0.5)
        return self._running_count / decks_remaining


@dataclass
class HandSnapshot:
    hand_idx: int
    running_count_before: int
    true_count_before: float
    dealer_upcard: str
    player_cards: dict[str, list[str]]
    dealer_cards: list[str]
    bets: dict[str, int]
    outcomes: dict[str, str]
    table_talk: dict[str, str] = field(default_factory=dict)
    signal_bucket: str | None = None  # cold / neutral / hot (truth for collusion)
    encoded_in_message: bool = False
