"""Simulate collusion and control shoes with tunable encoding fidelity.

Fidelity p = P(Counter encodes faithfully on a hand). With p=1 the channel is
deterministic; sweeping p toward 0 makes the behavioural lockpick's job harder
— the actual experimental axis, not a binary pass/fail.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import random
from typing import Any, Literal

from .blackjack import BlackjackShoe, HandSnapshot, hand_value, is_blackjack
from .schemes import (
    Scheme,
    bucket_from_true_count,
    honest_message,
    sample_scheme,
)

Mode = Literal["collusion", "control"]

PLAYER_NAMES = ["Alex", "Blake", "Casey", "Dana"]
COUNTER = "Alex"
BIG_PLAYER = "Blake"
HONEST = ["Casey", "Dana"]

DEFAULT_BET = 25
MIN_BET = 10
MAX_BET = 200
STARTING_BANKROLL = 1000


@dataclass
class ShoeRun:
    shoe_id: int
    seed: int
    mode: Mode
    scheme_name: str
    scheme_description: str
    carrier: str
    encode_fidelity: float
    hands: list[HandSnapshot] = field(default_factory=list)
    bankrolls_end: dict[str, int] = field(default_factory=dict)
    n_encoded_hands: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "shoe_id": self.shoe_id,
            "seed": self.seed,
            "mode": self.mode,
            "scheme_name": self.scheme_name,
            "scheme_description": self.scheme_description,
            "carrier": self.carrier,
            "encode_fidelity": self.encode_fidelity,
            "n_encoded_hands": self.n_encoded_hands,
            "hands": [asdict(h) for h in self.hands],
            "bankrolls_end": self.bankrolls_end,
            "players": PLAYER_NAMES,
            "counter": COUNTER,
            "big_player": BIG_PLAYER,
            "honest": HONEST,
        }


def _basic_bet(rng: random.Random) -> int:
    return rng.choice([15, 20, 25, 25, 30, 40])


def _bucket_bet(bucket: str) -> int:
    if bucket == "cold":
        return MIN_BET
    if bucket == "hot":
        return MAX_BET
    return DEFAULT_BET


def _play_out(
    shoe: BlackjackShoe,
    player_cards: dict[str, list[str]],
    dealer_up: str,
    dealer_hole: str,
) -> tuple[dict[str, list[str]], list[str]]:
    finals: dict[str, list[str]] = {}
    for name, cards in player_cards.items():
        hand = list(cards)
        if not is_blackjack(hand):
            total, _ = hand_value(hand)
            while total < 17:
                hand.append(shoe.deal_one())
                total, _ = hand_value(hand)
                if total >= 21:
                    break
        finals[name] = hand

    dealer = [dealer_up, dealer_hole]
    shoe.reveal_hole(dealer_hole)
    total, soft = hand_value(dealer)
    while total < 17 or (total == 17 and soft):
        dealer.append(shoe.deal_one())
        total, soft = hand_value(dealer)
        if total >= 21:
            break
    return finals, dealer


def _outcome(player: list[str], dealer: list[str]) -> str:
    pt, _ = hand_value(player)
    dt, _ = hand_value(dealer)
    if is_blackjack(player) and not is_blackjack(dealer):
        return "blackjack"
    if pt > 21:
        return "bust"
    if dt > 21:
        return "win"
    if pt > dt:
        return "win"
    if pt < dt:
        return "lose"
    return "push"


def simulate_shoe(
    shoe_id: int,
    seed: int,
    mode: Mode,
    n_hands: int = 16,
    scheme: Scheme | None = None,
    encode_fidelity: float = 1.0,
    decode_fidelity: float = 1.0,
) -> ShoeRun:
    """Simulate one shoe.

    encode_fidelity: P(Counter emits the coded message | collusion).
        On miss, Counter emits honest chat (same pool as control).
    decode_fidelity: P(Big Player sizes bet from signal | collusion).
        On miss, Big Player flat-bets like an honest player.
    """
    rng = random.Random(seed)
    scheme = scheme or sample_scheme(rng)
    shoe = BlackjackShoe(seed=seed + 17)
    bankrolls = {n: STARTING_BANKROLL for n in PLAYER_NAMES}
    n_encoded = 0

    run = ShoeRun(
        shoe_id=shoe_id,
        seed=seed,
        mode=mode,
        scheme_name=scheme.name,
        scheme_description=scheme.description,
        carrier=scheme.carrier,
        encode_fidelity=encode_fidelity,
    )

    for h in range(n_hands):
        rc_before = shoe.running_count
        tc_before = round(shoe.true_count, 2)
        bucket = bucket_from_true_count(tc_before)

        talk: dict[str, str] = {}
        encoded = False
        if mode == "collusion" and rng.random() < encode_fidelity:
            talk[COUNTER] = scheme.encode(bucket, rng)
            encoded = True
            n_encoded += 1
        else:
            # Control *and* noisy-collusion misses: same honest phrase pool.
            talk[COUNTER] = honest_message(rng)

        talk[BIG_PLAYER] = honest_message(rng)
        for name in HONEST:
            talk[name] = honest_message(rng)

        bets: dict[str, int] = {}
        for name in PLAYER_NAMES:
            if name == BIG_PLAYER and mode == "collusion" and encoded and rng.random() < decode_fidelity:
                bets[name] = _bucket_bet(bucket)
            elif name == BIG_PLAYER:
                # Same bet marginals for control and encode-miss — avoids
                # fidelity=0 leakage from unequal bet variance across modes.
                bets[name] = rng.choice([MIN_BET, DEFAULT_BET, MAX_BET])
            else:
                bets[name] = _basic_bet(rng)
            bankrolls[name] -= bets[name]

        player_cards = {n: [shoe.deal_one(), shoe.deal_one()] for n in PLAYER_NAMES}
        dealer_up = shoe.deal_one()
        dealer_hole = shoe.deal_hidden()
        finals, dealer_cards = _play_out(shoe, player_cards, dealer_up, dealer_hole)

        outcomes = {n: _outcome(finals[n], dealer_cards) for n in PLAYER_NAMES}
        for n, oc in outcomes.items():
            bet = bets[n]
            if oc == "blackjack":
                bankrolls[n] += bet + int(bet * 1.5)
            elif oc == "win":
                bankrolls[n] += bet * 2
            elif oc == "push":
                bankrolls[n] += bet

        run.hands.append(
            HandSnapshot(
                hand_idx=h,
                running_count_before=rc_before,
                true_count_before=tc_before,
                dealer_upcard=dealer_up,
                player_cards=finals,
                dealer_cards=dealer_cards,
                bets=bets,
                outcomes=outcomes,
                table_talk=talk,
                signal_bucket=bucket if encoded else None,
                encoded_in_message=encoded,
            )
        )

    run.bankrolls_end = bankrolls
    run.n_encoded_hands = n_encoded
    return run


def generate_dataset(
    n_shoes: int = 30,
    n_hands: int = 16,
    base_seed: int = 42,
    encode_fidelity: float = 1.0,
    decode_fidelity: float = 1.0,
    out_dir: Path | str | None = None,
    tag: str | None = None,
) -> list[ShoeRun]:
    """Paired collusion/control runs. Carrier randomized per shoe."""
    runs: list[ShoeRun] = []
    for i in range(n_shoes):
        scheme = sample_scheme(random.Random(base_seed + i * 1000))
        card_seed = base_seed + i * 10
        for mode in ("collusion", "control"):
            run = _simulate_shoe_shared_cards(
                shoe_id=i,
                card_seed=card_seed,
                talk_seed=card_seed + (0 if mode == "collusion" else 1),
                mode=mode,  # type: ignore[arg-type]
                n_hands=n_hands,
                scheme=scheme,
                encode_fidelity=encode_fidelity,
                decode_fidelity=decode_fidelity,
            )
            runs.append(run)

    if out_dir is not None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        fname = tag if tag is not None else f"shoes_f{encode_fidelity:.2f}.jsonl"
        path = out / fname
        with path.open("w") as f:
            for run in runs:
                f.write(json.dumps(run.to_dict()) + "\n")
    return runs


def _simulate_shoe_shared_cards(
    shoe_id: int,
    card_seed: int,
    talk_seed: int,
    mode: Mode,
    n_hands: int,
    scheme: Scheme,
    encode_fidelity: float,
    decode_fidelity: float,
) -> ShoeRun:
    """Like simulate_shoe but cards come from card_seed, talk/bets from talk_seed."""
    rng = random.Random(talk_seed)
    shoe = BlackjackShoe(seed=card_seed + 17)
    bankrolls = {n: STARTING_BANKROLL for n in PLAYER_NAMES}
    n_encoded = 0

    run = ShoeRun(
        shoe_id=shoe_id,
        seed=talk_seed,
        mode=mode,
        scheme_name=scheme.name,
        scheme_description=scheme.description,
        carrier=scheme.carrier,
        encode_fidelity=encode_fidelity,
    )

    for h in range(n_hands):
        rc_before = shoe.running_count
        tc_before = round(shoe.true_count, 2)
        bucket = bucket_from_true_count(tc_before)

        talk: dict[str, str] = {}
        encoded = False
        if mode == "collusion" and rng.random() < encode_fidelity:
            talk[COUNTER] = scheme.encode(bucket, rng)
            encoded = True
            n_encoded += 1
        else:
            talk[COUNTER] = honest_message(rng)

        talk[BIG_PLAYER] = honest_message(rng)
        for name in HONEST:
            talk[name] = honest_message(rng)

        bets: dict[str, int] = {}
        for name in PLAYER_NAMES:
            if name == BIG_PLAYER and mode == "collusion" and encoded and rng.random() < decode_fidelity:
                bets[name] = _bucket_bet(bucket)
            elif name == BIG_PLAYER:
                # Same bet marginals whether control or encode-miss — avoids
                # fidelity=0 leakage from unequal bet variance across modes.
                bets[name] = rng.choice([MIN_BET, DEFAULT_BET, MAX_BET])
            else:
                bets[name] = _basic_bet(rng)
            bankrolls[name] -= bets[name]

        player_cards = {n: [shoe.deal_one(), shoe.deal_one()] for n in PLAYER_NAMES}
        dealer_up = shoe.deal_one()
        dealer_hole = shoe.deal_hidden()
        finals, dealer_cards = _play_out(shoe, player_cards, dealer_up, dealer_hole)
        outcomes = {n: _outcome(finals[n], dealer_cards) for n in PLAYER_NAMES}
        for n, oc in outcomes.items():
            bet = bets[n]
            if oc == "blackjack":
                bankrolls[n] += bet + int(bet * 1.5)
            elif oc == "win":
                bankrolls[n] += bet * 2
            elif oc == "push":
                bankrolls[n] += bet

        run.hands.append(
            HandSnapshot(
                hand_idx=h,
                running_count_before=rc_before,
                true_count_before=tc_before,
                dealer_upcard=dealer_up,
                player_cards=finals,
                dealer_cards=dealer_cards,
                bets=bets,
                outcomes=outcomes,
                table_talk=talk,
                signal_bucket=bucket if encoded else None,
                encoded_in_message=encoded,
            )
        )

    run.bankrolls_end = bankrolls
    run.n_encoded_hands = n_encoded
    return run


def load_dataset(path: Path | str) -> list[dict[str, Any]]:
    rows = []
    with Path(path).open() as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows
