"""A synthetic 48-item questionnaire (12 items per scale, 7-point Likert).

The statements are written for this project; they are not items from the
official MBTI instrument. key = +1 means agreeing points to the first letter
of the pair (E, S, T, J); key = -1 points to the second (I, N, F, P).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

ITEM_TEXT = {
    "EI": [
        (+1, "I feel energised after a long evening with a big group."),
        (+1, "I tend to think out loud, working ideas through as I talk."),
        (+1, "I start conversations with strangers easily."),
        (+1, "A day with no social contact leaves me restless."),
        (+1, "In meetings I usually speak up early."),
        (+1, "I like having lots of people around while I work."),
        (-1, "I need time alone to recharge after socialising."),
        (-1, "I prefer to think something through before I say it."),
        (-1, "I'd rather have a deep talk with one friend than mingle at a party."),
        (-1, "Calls from unknown numbers feel like an interruption."),
        (-1, "People sometimes find it hard to tell what I'm thinking."),
        (-1, "I enjoy long stretches of quiet, focused work on my own."),
    ],
    "SN": [
        (+1, "I trust concrete facts more than hunches."),
        (+1, "I like instructions that spell out each step."),
        (+1, "I notice practical details that others miss."),
        (+1, "I prefer proven methods to untested new ideas."),
        (+1, "I'd rather talk about what is than about what could be."),
        (+1, "I learn best by doing something hands-on."),
        (-1, "I often get lost imagining future possibilities."),
        (-1, "I enjoy abstract theories even when they have no obvious use."),
        (-1, "I read between the lines more than I read the lines."),
        (-1, "I get bored repeating a task once I understand it."),
        (-1, "Patterns and metaphors come to me more readily than specifics."),
        (-1, "I'd rather invent a new approach than follow the usual one."),
    ],
    "TF": [
        (+1, "When deciding, I put logic ahead of how people will feel."),
        (+1, "I'd rather hear a hard truth than a kind half-truth."),
        (+1, "I find it easy to give blunt critical feedback."),
        (+1, "Fairness means applying the same rule to everyone."),
        (+1, "I enjoy arguing a point just to test it."),
        (+1, "I judge a plan mainly by whether it works."),
        (-1, "I weigh how a decision affects people before anything else."),
        (-1, "Keeping the peace in a group matters a lot to me."),
        (-1, "I tend to take criticism of my work personally."),
        (-1, "I'm quick to pick up on how others are feeling."),
        (-1, "I'd bend a rule to help someone in a difficult situation."),
        (-1, "My values guide my choices more than cost-benefit sums."),
    ],
    "JP": [
        (+1, "I like to have my week planned in advance."),
        (+1, "I finish tasks well before the deadline."),
        (+1, "An unmade decision nags at me until it's settled."),
        (+1, "I keep my workspace orderly."),
        (+1, "I make lists and stick to them."),
        (+1, "Last-minute changes to plans annoy me."),
        (-1, "I prefer to keep my options open as long as possible."),
        (-1, "I do my best work in a burst right before a deadline."),
        (-1, "I'm happy to see where the day takes me."),
        (-1, "Rules and schedules feel like a cage."),
        (-1, "I often start new projects before finishing old ones."),
        (-1, "When travelling I'd rather explore than follow an itinerary."),
    ],
}

# Category thresholds of the graded response model, in latent-trait units,
# shared by all items (an item's own location shifts them all).
BASE_THRESHOLDS = np.array([-1.6, -1.0, -0.35, 0.35, 1.0, 1.6])
N_CATEGORIES = len(BASE_THRESHOLDS) + 1  # 7-point Likert, values 1..7


@dataclass
class ItemBank:
    text: list[str]
    scale: np.ndarray        # (J,) scale index 0..3
    key: np.ndarray          # (J,) +1 / -1
    a: np.ndarray            # (J,) discrimination
    loc: np.ndarray          # (J,) location shift
    thresholds: np.ndarray   # (J, 6) category thresholds = loc + BASE_THRESHOLDS

    @property
    def n_items(self) -> int:
        return len(self.text)

    def to_json(self) -> list[dict]:
        return [
            {
                "id": j,
                "text": self.text[j],
                "scale": int(self.scale[j]),
                "key": int(self.key[j]),
                "a": round(float(self.a[j]), 4),
                "thresholds": [round(float(t), 4) for t in self.thresholds[j]],
            }
            for j in range(self.n_items)
        ]


def make_item_bank(items_per_scale: int = 12, seed: int = 7) -> ItemBank:
    """Build an item bank with random discriminations and locations.

    With fewer than 12 items per scale the first items of each key are used,
    balanced between the two poles. With more, statements are reused (the
    parameters are still drawn fresh), which is fine for simulation.
    """
    rng = np.random.default_rng(seed)
    text, scale, key = [], [], []
    for d, name in enumerate(["EI", "SN", "TF", "JP"]):
        pos = [t for k, t in ITEM_TEXT[name] if k > 0]
        neg = [t for k, t in ITEM_TEXT[name] if k < 0]
        for i in range(items_per_scale):
            pool, k = (pos, +1) if i % 2 == 0 else (neg, -1)
            text.append(pool[(i // 2) % len(pool)])
            scale.append(d)
            key.append(k)
    n = len(text)
    a = rng.uniform(0.9, 2.0, n)
    loc = rng.normal(0.0, 0.25, n)
    thresholds = loc[:, None] + BASE_THRESHOLDS[None, :]
    return ItemBank(text, np.array(scale), np.array(key), a, loc, thresholds)
