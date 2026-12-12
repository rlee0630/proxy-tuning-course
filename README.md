# Selective Proxy-Tuning

Selective proxy-tuning uses two auxiliary models to adjust the base model’s predictions only when it is uncertain about the next token. We compare its accuracy and generation time with Full Proxy, which applies guidance at every step. [Original paper](https://arxiv.org/abs/2401.08565)

We use Qwen2.5-3B as the base model and Qwen2.5-0.5B as the anti-expert. The expert is Qwen2.5-0.5B-Instruct for math and Qwen2.5-Coder-0.5B for code. When guidance resumes, each auxiliary model processes the skipped tokens in a single forward pass to update its KV cache.

## Results

| Evaluation | Selection metric | Base-only score | Full Proxy score | Selective score | Mean generation time (Full → Selective) |
|---|---|---:|---:|---:|---:|
| GSM8K accuracy | Top-1 probability | 63.68% | 41.09% | 41.32% | 6.709 → 5.598 s/problem |
| HumanEval greedy pass@1 | Entropy | 38.17% | 23.66% | 35.11% | 1.597 → 0.986 s/completion |
| HumanEval sampling pass@5 | Entropy | 60.31% | 43.51% | 53.44% | 2.985 → 1.394 s/completion |

Base-only scored highest in all three evaluations. The gains below are relative to Full Proxy.

- **GSM8K** — Selective guidance increased the number of correct answers from 542 to 545 out of 1,319 and reduced mean generation time per problem by 16.56%. [Results plot](results/gsm8k/accuracy-latency.png)
- **HumanEval** — We calibrated thresholds for four uncertainty metrics on 33 problems using greedy decoding, then reused them for both greedy decoding and sampling on the same 131 test problems. With five sampled completions per problem, entropy raised pass@5 by 9.92 percentage points and reduced mean generation time per completion by 53.29%. Probability gap had the highest selective pass@5 at 54.20%. [Greedy results](results/selective-code/humaneval/greedy/b9d58c8303044435/test-summary.csv) · [Sampling results](results/selective-code/humaneval/sampling-pass5/6b66b601f22f9de7/test-summary.csv)

**DS-1000** pass@5 evaluation is in progress on a subset of 200 problems, with 40 for calibration and 160 for testing. [Experiment configuration](configs/ds1000_sampling_pass5.toml)

## Running the experiments

Use a CUDA-enabled PyTorch environment. HumanEval grading also requires Docker.

```bash
python -m pip install -r requirements.txt
python -m scripts.run_gsm8k
docker build --target humaneval -t proxy-grade-humaneval eval/code
python -m scripts.run_selective_code run --config configs/humaneval_greedy.toml
```

To reproduce HumanEval sampling, set `frozen_from` to the output directory of a completed local greedy run. [Sampling configuration](configs/humaneval_sampling_pass5.toml)
