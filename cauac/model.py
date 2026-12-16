"""BERT intent classifier with an optional OOD head, plus CAUAC losses."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel


class IntentModel(nn.Module):
    def __init__(self, encoder_name: str, num_intents: int, dropout: float, with_ood_head: bool):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(
            encoder_name,
            hidden_dropout_prob=dropout,
            attention_probs_dropout_prob=dropout,
        )
        hidden = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.intent_head = nn.Linear(hidden, num_intents)
        self.ood_head = nn.Linear(hidden, 1) if with_ood_head else None

    def forward(self, input_ids, attention_mask) -> dict:
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        features = hidden[:, 0]
        h = self.dropout(features)
        logits = self.intent_head(h)
        ood_logit = self.ood_head(h).squeeze(-1) if self.ood_head is not None else None
        return {"logits": logits, "ood_logit": ood_logit, "features": features}


def cauac_loss(out: dict, labels: torch.Tensor, pos_weight: float, oe_lambda: float):
    logits = out["logits"]
    oos = labels == -1
    ind = ~oos
    zero = logits.new_zeros(())

    ce = F.cross_entropy(logits[ind], labels[ind]) if ind.any() else zero
    if out.get("ood_logit") is not None:
        bce = F.binary_cross_entropy_with_logits(
            out["ood_logit"],
            oos.to(logits.dtype),
            pos_weight=torch.tensor(pos_weight, dtype=logits.dtype, device=logits.device),
        )
    else:
        bce = zero
    if oos.any():
        oe = -F.log_softmax(logits[oos], dim=-1).mean(dim=-1).mean()
    else:
        oe = zero

    total = ce + bce + oe_lambda * oe
    return total, {"ce": float(ce.detach()), "bce": float(bce.detach()), "oe": float(oe.detach())}


def baseline_loss(out: dict, labels: torch.Tensor) -> torch.Tensor:
    logits = out["logits"]
    ind = labels != -1
    if not ind.any():
        return logits.new_zeros(())
    return F.cross_entropy(logits[ind], labels[ind])


def enable_mc_dropout(model: nn.Module) -> None:
    model.eval()
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.train()
