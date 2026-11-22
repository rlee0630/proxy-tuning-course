from dataclasses import dataclass

import torch


METRICS = ("margin", "entropy", "top1_probability")


def score(logits, metric):
    """One next-token distribution over the shared vocabulary, in FP32."""
    if metric == "margin":
        first, second = logits.topk(2).values
        return first - second
    if metric == "entropy":
        log_p = logits.log_softmax(dim=0)
        return -torch.dot(log_p.exp(), log_p)
    if metric == "top1_probability":
        return (logits.max() - logits.logsumexp(dim=0)).exp()
    raise ValueError(f"Unknown gate metric {metric!r}")


@dataclass(frozen=True)
class Gate:
    metric: str
    threshold: float

    def __call__(self, logits):
        value = score(logits, self.metric)
        if self.metric == "entropy":
            return bool(value > self.threshold)
        return bool(value < self.threshold)
