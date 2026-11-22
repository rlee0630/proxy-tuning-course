import torch


def next_logits(model, input_ids, cache, width):
    # Batch size one, no padding. Qwen derives causal positions from this model's cache.
    output = model(input_ids=input_ids, cache=cache, use_cache=True, logits_to_keep=1)
    return output.logits[0, -1, :width].float(), output.cache


class LazyCache:
    """A single model's private prompt and its cursor in the shared continuation."""

    def __init__(self, model, prompt, width):
        self.model = model
        self.prompt = prompt
        self.width = width
        self.cache = None
        self.consumed = 0
        self.processed_tokens = 0

    def advance(self, history):
        pending = history[self.consumed:]
        if self.cache is None:
            pending = [self.prompt, *pending]
        input_ids = pending[0] if len(pending) == 1 else torch.cat(pending, dim=1)
        logits, self.cache = next_logits(self.model, input_ids, self.cache, self.width)
        self.consumed = len(history)
        self.processed_tokens += input_ids.numel()
        return logits
