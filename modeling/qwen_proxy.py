from dataclasses import dataclass
from time import perf_counter

import torch

from .lazy_cache import LazyCache, next_logits


LARGE = "Qwen/Qwen2.5-3B"
ANTI = "Qwen/Qwen2.5-0.5B"
EXPERT = "Qwen/Qwen2.5-0.5B-Instruct"
REVISIONS = {
    LARGE: "3aab1f1954e9cc14eb9509a215f9e5ca08227a9b",
    ANTI: "060db6499f32faf8b98477b0a26969ef7d8b9987",
    EXPERT: "7ae557604adf67be50417f59c2c2f167def9a775",
}
CODER = "Qwen/Qwen2.5-Coder-0.5B"
CODE_REVISIONS = {LARGE: REVISIONS[LARGE], ANTI: REVISIONS[ANTI],
                  CODER: "8123ea2e9354afb7ffcc6c8641d1b2f5ecf18301"}


@dataclass
class Generation:
    ids: list[int]
    text: str
    seconds: float
    proxy_steps: int
    small_tokens: int
    catchup_ms: float
    expert_tokens: int = 0
    anti_tokens: int = 0


def load_model(name, revision):
    from transformers import AutoModelForCausalLM
    return AutoModelForCausalLM.from_pretrained(
        name, revision=revision, dtype=torch.bfloat16, attn_implementation="sdpa",
    ).to("cuda:0").eval()


def sample_token(logits, temperature, top_p, generator):
    scaled = logits / temperature
    if top_p == 1:
        return torch.multinomial(scaled.softmax(0), 1, generator=generator)
    values, indices = scaled.sort(descending=True)
    probs = values.softmax(0)
    # Retain the token which takes cumulative mass across the cutoff.
    remove = probs.cumsum(0)[:-1] >= top_p
    probs[1:].masked_fill_(remove, 0)
    return indices[torch.multinomial(probs, 1, generator=generator)]


class QwenProxy:
    def __init__(self, *, code=False):
        from transformers import AutoTokenizer
        if not torch.cuda.is_available():
            raise RuntimeError(
                "Qwen inference requires CUDA. Check nvidia-smi and /dev/dxg "
                "in the current WSL2 session."
            )
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("This experiment requires CUDA BF16 support.")
        self.code = code
        self.expert_name = CODER if code else EXPERT
        self.revisions = CODE_REVISIONS if code else REVISIONS
        self.tokenizer = AutoTokenizer.from_pretrained(LARGE, revision=self.revisions[LARGE])
        self.vocab = self.tokenizer.get_vocab()
        self.width = len(self.vocab)
        if set(self.vocab.values()) != set(range(self.width)):
            raise ValueError("The base tokenizer must have contiguous token IDs.")
        self.stop_ids = {self.tokenizer.eos_token_id, self.vocab["<|im_end|>"]}
        self.large = self.expert = self.anti = self.chat_tokenizer = None
        if code:
            for name in (CODER, ANTI):
                self.check_vocab(AutoTokenizer.from_pretrained(name, revision=self.revisions[name]))
        else:
            self.prepare("large_only")

    def check_vocab(self, tokenizer):
        vocab = tokenizer.get_vocab()
        if any(vocab.get(token) != idx for token, idx in self.vocab.items()):
            raise ValueError(f"Token ID mismatch in {tokenizer.name_or_path}")

    def model(self, name):
        model = load_model(name, self.revisions[name])
        if model.get_output_embeddings().weight.shape[0] < self.width:
            raise ValueError("Model output is smaller than the shared vocabulary.")
        return model

    def prepare(self, mode):
        if mode != "expert_only" and self.large is None:
            self.large = self.model(LARGE)
        if mode in ("full_proxy", "adaptive_proxy"):
            self.load_proxy()
        elif mode == "expert_only" and self.expert is None:
            self.expert = self.model(self.expert_name)

    def load_proxy(self):
        if self.anti is None:
            if not self.code:
                from transformers import AutoTokenizer
                self.check_vocab(AutoTokenizer.from_pretrained(ANTI, revision=self.revisions[ANTI]))
                self.chat_tokenizer = AutoTokenizer.from_pretrained(EXPERT, revision=self.revisions[EXPERT])
                self.check_vocab(self.chat_tokenizer)
            self.anti = self.model(ANTI)
        if self.expert is None:
            self.expert = self.model(self.expert_name)

    def prompts(self, question, use_proxy):
        if self.code:
            ids = self.tokenizer(question, add_special_tokens=False, return_tensors="pt").input_ids.to("cuda:0")
            return ids, ids if use_proxy else None
        content = "Answer the following question.\n\nQuestion: " + question.strip()
        base = self.tokenizer(
            content + "\nAnswer:", add_special_tokens=False, return_tensors="pt",
        ).input_ids.to(self.large.device)
        if not use_proxy:
            return base, None
        chat = self.chat_tokenizer.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=False, add_generation_prompt=True,
        )
        expert = self.chat_tokenizer(
            chat + "Answer:", add_special_tokens=False, return_tensors="pt",
        ).input_ids.to(self.large.device)
        return base, expert

    @torch.inference_mode()
    def generate(self, question, mode, max_new_tokens=256, alpha=1.0, fixed=False,
                 gate=None, observe=None, generator=None, temperature=0.8, top_p=0.95, stops=(), prefix_ids=()):
        if mode not in ("large_only", "expert_only", "full_proxy", "adaptive_proxy") or max_new_tokens < 1:
            raise ValueError("Invalid decoding mode or token limit.")
        if (mode == "adaptive_proxy") != (gate is not None):
            raise ValueError("Pass a gate for adaptive_proxy only.")
        if mode == "expert_only" and not self.code:
            raise ValueError("expert_only requires the code completion protocol.")
        use_proxy = mode in ("full_proxy", "adaptive_proxy")
        self.prepare(mode)
        primary = self.expert if mode == "expert_only" else self.large
        suffix_length = max(map(len, stops), default=0) + 2
        torch.cuda.synchronize()
        start = perf_counter()
        base, chat = self.prompts(question, use_proxy)
        if prefix_ids:
            if not self.code:
                raise ValueError("Forced shared prefixes require the code completion protocol.")
            base = torch.cat((base, torch.tensor([prefix_ids], device=base.device)), dim=1)
            if use_proxy:
                chat = base
        if use_proxy:
            expert = LazyCache(self.expert, chat, self.width)
            anti = LazyCache(self.anti, base, self.width)
        large_cache = None
        history = []
        proxy_steps = 0
        last_on = -1
        catchup_events = []
        ids = []
        stop_prefix = list(prefix_ids[-suffix_length:])
        for step in range(max_new_tokens):
            large_input = history[-1] if history else base
            logits, large_cache = next_logits(primary, large_input, large_cache, self.width)
            if observe is not None:
                observe(logits)
            on = mode == "full_proxy" or (gate is not None and gate(logits))
            if on:
                catchup = step > last_on + 1
                if catchup:
                    begin = torch.cuda.Event(enable_timing=True)
                    end = torch.cuda.Event(enable_timing=True)
                    begin.record()
                plus = expert.advance(history)
                minus = anti.advance(history)
                if catchup:
                    end.record()
                    catchup_events.append((begin, end))
                logits = logits + alpha * (plus - minus)
                proxy_steps += 1
                last_on = step
            selected = logits.argmax() if generator is None else sample_token(logits, temperature, top_p, generator)
            token = selected.view(1, 1)
            history.append(token)
            ids.append(token.item())
            if not fixed and ids[-1] in self.stop_ids:
                break
            if stops and not fixed:
                tail_ids = ids[-suffix_length:]
                if stop_prefix and len(tail_ids) < suffix_length:
                    tail_ids = stop_prefix[-(suffix_length-len(tail_ids)):] + tail_ids
                tail = self.tokenizer.decode(tail_ids, clean_up_tokenization_spaces=False)
                if any(marker in tail for marker in stops):
                    break
        text = (self.tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
                if self.code else self.tokenizer.decode(ids, skip_special_tokens=True))
        torch.cuda.synchronize()
        seconds = perf_counter() - start
        expert_tokens = expert.processed_tokens if use_proxy else 0
        if mode == "expert_only":
            expert_tokens = base.numel() + len(ids) - 1
        anti_tokens = anti.processed_tokens if use_proxy else 0
        catchup_ms = sum(begin.elapsed_time(end) for begin, end in catchup_events)
        return Generation(ids, text, seconds, proxy_steps, expert_tokens + anti_tokens,
                          catchup_ms, expert_tokens, anti_tokens)

    @torch.inference_mode()
    def replay(self, prompt, ids, *, with_proxy, alpha=1.0):
        """Teacher-force saved token IDs, yielding distributions at identical prefixes."""
        if not self.code:
            raise ValueError("Replay expects a raw code prompt.")
        self.prepare("full_proxy" if with_proxy else "large_only")
        x, _ = self.prompts(prompt, with_proxy)
        tokens = torch.tensor([ids], device=x.device)
        cache = expert_cache = anti_cache = None
        for step in range(len(ids)):
            inputs = x if step == 0 else tokens[:, step - 1:step]
            base, cache = next_logits(self.large, inputs, cache, self.width)
            proxy = None
            if with_proxy:
                plus, expert_cache = next_logits(self.expert, inputs, expert_cache, self.width)
                minus, anti_cache = next_logits(self.anti, inputs, anti_cache, self.width)
                proxy = base + alpha * (plus - minus)
            yield base, proxy
