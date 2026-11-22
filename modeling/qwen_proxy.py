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


@dataclass
class Generation:
    ids: list[int]
    text: str
    seconds: float
    proxy_steps: int
    small_tokens: int
    catchup_ms: float


def load_checkpoint(name):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(name, revision=REVISIONS[name])
    model = AutoModelForCausalLM.from_pretrained(
        name, revision=REVISIONS[name], dtype=torch.bfloat16, attn_implementation="sdpa",
    ).to("cuda:0").eval()
    return model, tokenizer


class QwenProxy:
    def __init__(self):
        if not torch.cuda.is_available():
            raise RuntimeError(
                "Qwen inference requires CUDA. Check nvidia-smi and /dev/dxg "
                "in the current WSL2 session."
            )
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("This experiment requires CUDA BF16 support.")
        self.large, self.tokenizer = load_checkpoint(LARGE)
        self.vocab = self.tokenizer.get_vocab()
        self.width = len(self.vocab)
        if set(self.vocab.values()) != set(range(self.width)):
            raise ValueError("The base tokenizer must have contiguous token IDs.")
        self.check_vocab(self.large, self.tokenizer)
        self.stop_ids = {self.tokenizer.eos_token_id, self.vocab["<|im_end|>"]}
        self.expert = self.anti = self.chat_tokenizer = None

    def check_vocab(self, model, tokenizer):
        vocab = tokenizer.get_vocab()
        if any(vocab.get(token) != idx for token, idx in self.vocab.items()):
            raise ValueError(f"Token ID mismatch in {model.config.name_or_path}")
        if model.get_output_embeddings().weight.shape[0] < self.width:
            raise ValueError("Model output is smaller than the shared vocabulary.")

    def load_proxy(self):
        if self.expert is None:
            anti, anti_tokenizer = load_checkpoint(ANTI)
            self.check_vocab(anti, anti_tokenizer)
            expert, chat_tokenizer = load_checkpoint(EXPERT)
            self.check_vocab(expert, chat_tokenizer)
            self.anti, self.expert, self.chat_tokenizer = anti, expert, chat_tokenizer

    def prompts(self, question, use_proxy):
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
                 gate=None, observe=None):
        if mode not in ("large_only", "full_proxy", "adaptive_proxy") or max_new_tokens < 1:
            raise ValueError("Invalid decoding mode or token limit.")
        if (mode == "adaptive_proxy") != (gate is not None):
            raise ValueError("Pass a gate for adaptive_proxy only.")
        use_proxy = mode != "large_only"
        if use_proxy:
            self.load_proxy()
        torch.cuda.synchronize()
        start = perf_counter()
        base, chat = self.prompts(question, use_proxy)
        if use_proxy:
            expert = LazyCache(self.expert, chat, self.width)
            anti = LazyCache(self.anti, base, self.width)
        large_cache = None
        history = []
        proxy_steps = 0
        last_on = -1
        catchup_events = []
        ids = []
        for step in range(max_new_tokens):
            large_input = history[-1] if history else base
            logits, large_cache = next_logits(self.large, large_input, large_cache, self.width)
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
            token = logits.argmax().view(1, 1)
            history.append(token)
            ids.append(token.item())
            if not fixed and ids[-1] in self.stop_ids:
                break
        text = self.tokenizer.decode(ids, skip_special_tokens=True)
        torch.cuda.synchronize()
        seconds = perf_counter() - start
        small_tokens = expert.processed_tokens + anti.processed_tokens if use_proxy else 0
        catchup_ms = sum(begin.elapsed_time(end) for begin, end in catchup_events)
        return Generation(ids, text, seconds, proxy_steps, small_tokens, catchup_ms)
