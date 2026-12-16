"""Simulated user (spec section 10).

| true label | decision | success | extra turns |
|------------|----------|---------|-------------|
| IND        | ANSWER, argmax == label        | yes | 0 |
| IND        | ANSWER, argmax != label        | no  | 0 |
| IND        | CLARIFY, label in top-2        | yes | 1 |
| IND        | CLARIFY, label not in top-2    | no  | 1 |
| IND        | DEFER (user rephrases)         | no  | 1 |
| OOS        | DEFER                          | yes | 0 |
| OOS        | ANSWER                         | no  | 0 |
| OOS        | CLARIFY                        | no  | 1 |

Both rates are means over all rows.
"""
from __future__ import annotations

import numpy as np

from cauac.decision import ANSWER, CLARIFY, DEFER


def simulate_user(decisions, probs, labels):
    decisions, probs, labels = np.asarray(decisions), np.asarray(probs, float), np.asarray(labels)
    n = len(decisions)
    ind = labels >= 0
    top1 = probs.argmax(1)
    top2 = np.argsort(-probs, axis=1)[:, :2]
    in_top2 = (top2 == labels[:, None]).any(1)
    ans, cla, dfr = decisions == ANSWER, decisions == CLARIFY, decisions == DEFER
    success = (ind & ans & (top1 == labels)) | (ind & cla & in_top2) | (~ind & dfr)
    extra = cla | (ind & dfr)
    if n == 0:
        return {"success_rate": 0.0, "mean_extra_turns": 0.0}
    return {"success_rate": float(success.mean()), "mean_extra_turns": float(extra.mean())}
