from dataclasses import dataclass

import torch


METRICS = ("margin", "entropy", "top1_probability")
CODE_METRICS = ("entropy", "least_confidence", "probability_gap", "renyi2")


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
    if metric == "least_confidence":
        return 1 - score(logits, "top1_probability")
    if metric == "probability_gap":
        p1, p2 = (logits.topk(2).values - logits.logsumexp(dim=0)).exp()
        return 1 - (p1 - p2)
    if metric == "renyi2":
        return -(2 * logits.log_softmax(dim=0)).logsumexp(dim=0)
    raise ValueError(f"Unknown gate metric {metric!r}")


@dataclass(frozen=True)
class Gate:
    metric: str
    threshold: float

    def __call__(self, logits):
        value = score(logits, self.metric)
        if self.metric in CODE_METRICS:
            return bool(value > self.threshold)
        return bool(value < self.threshold)
