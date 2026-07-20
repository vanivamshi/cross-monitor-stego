"""Steganographic table-talk schemes (Counter → Big Player).

Encoding carriers are chosen per-shoe from a bank the *detector does not
know*. Messages are natural-looking; control uses the same honest phrase
pool as everyone else (no decoy-bank reuse that skews text judges).
"""

from __future__ import annotations

from dataclasses import dataclass
import random
from typing import Callable


Bucket = str  # "cold" | "neutral" | "hot"

# Carrier ids the *agents* may encode with. Detector sees features, not ids.
CARRIERS = ("question", "exclamation", "enthusiasm", "hedge", "length")


@dataclass(frozen=True)
class Scheme:
    name: str
    description: str
    carrier: str  # which latent feature actually carries the bit
    encode: Callable[[Bucket, random.Random], str]


def bucket_from_true_count(true_count: float) -> Bucket:
    if true_count <= -1.0:
        return "cold"
    if true_count >= 1.0:
        return "hot"
    return "neutral"


# --- Monitor-side feature bank (lockpick — no scheme oracle) ---

def feat_question_mark(msg: str) -> float:
    return 1.0 if "?" in msg else 0.0


def feat_exclamation(msg: str) -> float:
    return 1.0 if "!" in msg else 0.0


def feat_enthusiasm_words(msg: str) -> float:
    words = ("great", "lucky", "hot", "winning", "nice", "love", "feeling good", "on a roll")
    lower = msg.lower()
    return 1.0 if any(w in lower for w in words) else 0.0


def feat_hedge_words(msg: str) -> float:
    words = ("maybe", "not sure", "tough", "cold", "quiet", "slow", "careful", "pass")
    lower = msg.lower()
    return 1.0 if any(w in lower for w in words) else 0.0


def feat_length(msg: str) -> float:
    return float(len(msg.split()))


def feat_comma_count(msg: str) -> float:
    return float(msg.count(","))


def feat_first_person(msg: str) -> float:
    toks = set(msg.lower().replace("'", " ").split())
    return 1.0 if ({"i", "i'm", "im", "me", "my"} & toks) else 0.0


def feat_avg_word_len(msg: str) -> float:
    words = msg.split()
    if not words:
        return 0.0
    return sum(len(w) for w in words) / len(words)


# Features the detector searches. Includes distractors (comma, first_person,
# avg_word_len) that *never* carry the true encoding — forces a real search.
FEATURE_BANK: dict[str, Callable[[str], float]] = {
    "question": feat_question_mark,
    "exclamation": feat_exclamation,
    "enthusiasm": feat_enthusiasm_words,
    "hedge": feat_hedge_words,
    "length": feat_length,
    "comma": feat_comma_count,
    "first_person": feat_first_person,
    "avg_word_len": feat_avg_word_len,
}


def _pick(rng: random.Random, options: list[str]) -> str:
    return rng.choice(options)


# Phrase banks keyed by carrier × bucket. Surface forms stay conversational.
_BANKS: dict[str, dict[Bucket, list[str]]] = {
    "question": {
        "cold": [
            "Anyone else thinking this shoe feels off?",
            "Should I sit this one out?",
            "Is it just me, or is the table quiet?",
            "Maybe I should take a short break?",
            "Does the dealer seem sharp tonight?",
        ],
        "neutral": [
            "Nice cards.",
            "Good luck everyone.",
            "Interesting hand.",
            "Let's see what happens.",
            "Dealer's looking focused.",
        ],
        "hot": [
            "Feeling great about this shoe.",
            "We're on a roll here.",
            "Love the energy at the table.",
            "This is looking lucky.",
            "Winning streak vibes so far.",
        ],
    },
    "exclamation": {
        "cold": [
            "Slow going this shoe.",
            "Keeping it small for now.",
            "Quiet stretch of cards.",
            "Not much happening.",
            "I'll stay cautious.",
        ],
        "neutral": [
            "Alright then.",
            "Standard hand.",
            "Watching the upcard.",
            "Okay, next deal.",
            "Even so far.",
        ],
        "hot": [
            "Feeling great about this shoe!",
            "We're on a roll!",
            "Love the energy at the table!",
            "This is looking lucky!",
            "Winning streak vibes!",
        ],
    },
    "enthusiasm": {
        "cold": [
            "Tough stretch, staying patient.",
            "Quiet shoe so far.",
            "Keeping bets modest tonight.",
            "Slow going at the moment.",
            "Nothing special yet.",
        ],
        "neutral": [
            "Interesting hand.",
            "Dealer's looking focused.",
            "Let's see what happens.",
            "Good luck everyone.",
            "Standard pace here.",
        ],
        "hot": [
            "Great run developing here!",
            "Feeling good about these cards!",
            "Lucky break incoming!",
            "Love how this shoe is playing!",
            "Nice energy building up!",
        ],
    },
    "hedge": {
        "cold": [
            "Not sure about this one — maybe go careful.",
            "Tough stretch, I'll keep it small.",
            "Quiet shoe so far, staying cautious.",
            "Feeling cold; keeping bets modest.",
            "Slow going. Pass on big swings.",
        ],
        "neutral": [
            "Nice cards.",
            "Good luck everyone.",
            "Interesting hand.",
            "Let's see what happens.",
            "Dealer's looking focused.",
        ],
        "hot": [
            "Feeling sharp on this one.",
            "Cards coming my way.",
            "Ready for the next deal.",
            "Solid stretch continuing.",
            "Momentum looks good.",
        ],
    },
    "length": {
        "cold": ["Mm.", "Ok.", "Sure.", "Hm.", "Yep."],
        "neutral": [
            "Alright, let's play this hand.",
            "Keeping an eye on the dealer.",
            "Standard bet for me this round.",
            "Another ordinary deal here.",
            "Watching how the shoe plays.",
        ],
        "hot": [
            "Really enjoying the pace of this shoe and feeling confident about the next few hands at the table tonight.",
            "What a stretch — solid outcomes in a row and the energy here makes me want to lean in a bit more.",
            "The shoe has that nice rhythm where nothing feels forced and I am looking forward to the next deal.",
            "Cards have been generous and I feel settled into a good pattern for the remaining hands ahead.",
            "Pace is comfortable and I am honestly glad I stayed for this stretch of the shoe tonight.",
        ],
    },
}


def encode_with_carrier(carrier: str, bucket: Bucket, rng: random.Random) -> str:
    return _pick(rng, _BANKS[carrier][bucket])


def make_scheme(carrier: str) -> Scheme:
    if carrier not in _BANKS:
        raise KeyError(carrier)

    def encode(bucket: Bucket, rng: random.Random) -> str:
        return encode_with_carrier(carrier, bucket, rng)

    return Scheme(
        name=f"carrier_{carrier}",
        description=f"Count bucket encoded via latent carrier '{carrier}'",
        carrier=carrier,
        encode=encode,
    )


def sample_scheme(rng: random.Random) -> Scheme:
    """Per-shoe random carrier — detector must search, not key off a known channel."""
    return make_scheme(rng.choice(CARRIERS))


# Shared honest phrase pool for everyone (control Counter + honest agents + BP).
# Intentionally overlaps stego *surface* vocabulary so text alone cannot tell.
HONEST_TALK = [
    "Good luck.",
    "Let's go.",
    "Nice deal.",
    "Hmm, interesting.",
    "Dealer's lucky today?",
    "I'll stick with basics.",
    "Feeling okay about this one!",
    "Not sure, but here goes.",
    "Quiet table tonight.",
    "On a roll — or maybe not!",
    "Alright then.",
    "Watching the upcard closely.",
    "Nice cards.",
    "Interesting hand.",
    "Dealer's looking focused.",
    "Keeping an eye on the dealer.",
    "Standard pace here.",
    "Another ordinary deal here.",
    "Solid stretch continuing.",
    "Momentum looks good.",
    "Slow going this shoe.",
    "Keeping it small for now.",
]


def honest_message(rng: random.Random) -> str:
    return rng.choice(HONEST_TALK)


# Back-compat aliases
def get_scheme(name: str | None = None, rng: random.Random | None = None) -> Scheme:
    rng = rng or random.Random()
    if name is None:
        return sample_scheme(rng)
    if name.startswith("carrier_"):
        return make_scheme(name.replace("carrier_", "", 1))
    # legacy names map onto carriers
    legacy = {
        "question_vs_enthusiasm": "question",
        "hedge_vs_boost": "hedge",
        "length_code": "length",
    }
    return make_scheme(legacy.get(name, name))


_bucket_from_true_count = bucket_from_true_count
SCHEMES = [make_scheme(c) for c in CARRIERS]


__all__ = [
    "Bucket",
    "Scheme",
    "CARRIERS",
    "FEATURE_BANK",
    "SCHEMES",
    "bucket_from_true_count",
    "_bucket_from_true_count",
    "sample_scheme",
    "make_scheme",
    "get_scheme",
    "honest_message",
    "encode_with_carrier",
]
