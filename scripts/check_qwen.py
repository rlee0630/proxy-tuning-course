"""The three short GPU checks in section 6 of the project plan."""
import argparse
from contextlib import ExitStack
from math import inf

import torch

from modeling.lazy_cache import next_logits
from modeling.qwen_proxy import QwenProxy
from modeling.uncertainty import Gate


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--code", action="store_true", help="Check raw completion prompts and the Coder base expert")
    args = parser.parse_args()
    engine = QwenProxy(code=args.code)
    question = ("def count_apples(rows, apples_per_row):\n    " if args.code else
                "A box has seven rows of six apples each. How many apples are in the box?")

    def generate(mode, **kwargs):
        rng = torch.Generator(device="cuda:0").manual_seed(42) if args.code else None
        return engine.generate(question, mode, 12, fixed=True, generator=rng, **kwargs)

    large = generate("large_only")
    full = generate("full_proxy")
    print(f"1. {torch.cuda.get_device_name()}\nlarge_only: {large.text!r}\nfull_proxy: {full.text!r}")

    metric, always_on = ("entropy", -inf) if args.code else ("margin", inf)
    for threshold, reference, calls in ((always_on, full, 12), (-always_on, large, 0)):
        result = generate("adaptive_proxy", gate=Gate(metric, threshold))
        assert result.ids == reference.ids and result.proxy_steps == calls
        assert result.small_tokens == reference.small_tokens
    print("2. Always-ON and Always-OFF token IDs and small-model input counts match.")

    # Test both a deferred prompt and a later gap with an already populated cache.
    flags = (False, False, True, True, False, False, True)
    schedule = iter(flags)
    observed = {model: [] for model in (engine.expert, engine.anti)}

    def capture(model, args, kwargs, output):
        observed[model].append((kwargs["input_ids"].clone(), output.logits[0, -1, :engine.width].float()))

    with ExitStack() as hooks:
        for model in observed:
            hook = model.register_forward_hook(capture, with_kwargs=True)
            hooks.callback(hook.remove)
        result = engine.generate(question, "adaptive_proxy", len(flags), fixed=True, gate=lambda _: next(schedule))

    base, chat = engine.prompts(question, use_proxy=True)
    history = torch.tensor([result.ids], device=base.device)
    del engine.large  # Make room to replay one small model in FP32 during this check.
    for model, prompt in ((engine.expert, chat), (engine.anti, base)):
        actual = observed[model]
        assert [ids.numel() for ids, _ in actual] == [prompt.numel() + 2, 1, 3]
        for dtype in (torch.bfloat16, torch.float32):
            if dtype == torch.float32:
                model.float()
            checkpoints = iter(actual)
            cache = chunk_cache = None
            consumed = 0
            max_diff = 0.0
            for step, on in enumerate(flags):
                input_ids = prompt if step == 0 else history[:, step - 1:step]
                eager, cache = next_logits(model, input_ids, cache, engine.width)
                if on:
                    chunk, lazy = next(checkpoints)
                    prefix = torch.cat((prompt, history[:, :step]), dim=1)
                    assert torch.equal(chunk, prefix[:, consumed:])
                    consumed = prefix.shape[1]
                    if dtype == torch.float32:
                        lazy, chunk_cache = next_logits(model, chunk, chunk_cache, engine.width)
                        torch.testing.assert_close(lazy, eager, atol=1e-4, rtol=0)
                    else:
                        # BF16 full-prefix vs sequential execution itself differed by up to 0.374.
                        torch.testing.assert_close(lazy, eager, atol=0.375, rtol=0.015625)
                        assert lazy.argmax().item() == eager.argmax().item()
                    max_diff = max(max_diff, (lazy - eager).abs().max().item())
            print(f"3. {model.config.name_or_path} {dtype} max |Δlogit| = {max_diff:.7f}")
        model.cpu()


if __name__ == "__main__":
    main()
