"""The three short GPU checks in section 6 of the project plan."""
from contextlib import ExitStack
from math import inf

import torch

from modeling.lazy_cache import next_logits
from modeling.qwen_proxy import QwenProxy
from modeling.uncertainty import Gate


@torch.inference_mode()
def main():
    engine = QwenProxy()
    question = "A box has seven rows of six apples each. How many apples are in the box?"
    large = engine.generate(question, "large_only", 12, fixed=True)
    full = engine.generate(question, "full_proxy", 12, fixed=True)
    print(f"1. {torch.cuda.get_device_name()}\nlarge_only: {large.text!r}\nfull_proxy: {full.text!r}")

    for threshold, reference, calls in ((inf, full, 12), (-inf, large, 0)):
        result = engine.generate(question, "adaptive_proxy", 12, fixed=True, gate=Gate("margin", threshold))
        assert result.ids == reference.ids and result.proxy_steps == calls
        assert result.small_tokens == reference.small_tokens
    print("2. Always-ON and Always-OFF token IDs and small-model input counts match.")

    # Test both a deferred prompt and a later gap with an already populated cache.
    flags = (False, False, True, True, False, False, True)
    schedule = iter(flags)
    observed = {model: [] for model in (engine.expert, engine.anti)}

    def capture(model, args, kwargs, output):
        observed[model].append((kwargs["input_ids"].numel(), output.logits[0, -1, :engine.width].float()))

    with ExitStack() as hooks:
        for model in observed:
            hook = model.register_forward_hook(capture, with_kwargs=True)
            hooks.callback(hook.remove)
        result = engine.generate(question, "adaptive_proxy", len(flags), fixed=True, gate=lambda _: next(schedule))

    base, chat = engine.prompts(question, use_proxy=True)
    history = torch.tensor([result.ids], device=base.device)
    for model, prompt in ((engine.expert, chat), (engine.anti, base)):
        actual = observed[model]
        assert [length for length, _ in actual] == [prompt.numel() + 2, 1, 3]
        checkpoints = iter(actual)
        cache = None
        max_diff = 0.0
        for step, on in enumerate(flags):
            input_ids = prompt if step == 0 else history[:, step - 1:step]
            eager, cache = next_logits(model, input_ids, cache, engine.width)
            if on:
                _, lazy = next(checkpoints)
                torch.testing.assert_close(lazy, eager, atol=0.25, rtol=0.015625)
                max_diff = max(max_diff, (lazy - eager).abs().max().item())
        print(f"3. {model.config.name_or_path} catch-up vs sequential max |Δlogit| = {max_diff:.4f}")


if __name__ == "__main__":
    main()
