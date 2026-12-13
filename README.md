# Selective Proxy-Tuning

Selective proxy-tuning uses two auxiliary models to adjust the base model’s predictions only when it is uncertain about the next token. We compare its accuracy and generation time with Full Proxy, which applies guidance at every step. [Original paper](https://arxiv.org/abs/2401.08565)

We use Qwen2.5-3B as the base model and Qwen2.5-0.5B as the anti-expert. The expert is Qwen2.5-0.5B-Instruct for math and Qwen2.5-Coder-0.5B for code. When guidance resumes, each auxiliary model processes the skipped tokens in a single forward pass to update its KV cache.

## Results

| Evaluation | Selection metric | Base-only score | Full Proxy score | Selective score | Mean generation time (Full → Selective) |
|---|---|---:|---:|---:|---:|
| GSM8K accuracy | Top-1 probability | 63.68% | 41.09% | 41.32% | 6.709 → 5.598 s/problem |
| HumanEval greedy pass@1 | Entropy | 38.17% | 23.66% | 35.11% | 1.597 → 0.986 s/completion |
| HumanEval sampling pass@5 | Entropy | 60.31% | 43.51% | 53.44% | 2.985 → 1.394 s/completion |
| DS-1000 sampling pass@5 | Least confidence | 41.88% | 30.00% | 42.50% | 3.719 → 2.086 s/completion |

Base-only scored highest on GSM8K and HumanEval. On DS-1000, least confidence solved one more test problem than base-only.

- **GSM8K** — Selective guidance increased the number of correct answers from 542 to 545 out of 1,319 and reduced mean generation time per problem by 16.56%. [Results plot](results/gsm8k/accuracy-latency.png)
- **HumanEval** — We calibrated thresholds for four uncertainty metrics on 33 problems using greedy decoding, then reused them for both greedy decoding and sampling on the same 131 test problems. With five sampled completions per problem, entropy raised pass@5 by 9.92 percentage points and reduced mean generation time per completion by 53.29%. Probability gap had the highest selective pass@5 at 54.20%. [Greedy results](results/selective-code/humaneval/greedy/b9d58c8303044435/test-summary.csv) · [Sampling results](results/selective-code/humaneval/sampling-pass5/6b66b601f22f9de7/test-summary.csv)
- **DS-1000** — We calibrated on 40 problems and sampled five completions per method on each of 160 test problems. Least confidence solved 68 problems, compared with 48 for Full Proxy, and reduced mean generation time per completion by 43.90%. [Test results](results/selective-code/ds1000/sampling-pass5/43f472ea2a0af824/test-summary.csv) · [Results by library](results/selective-code/ds1000/sampling-pass5/43f472ea2a0af824/test-by-library.csv) · [Experiment configuration](configs/ds1000_sampling_pass5.toml)

## Running the experiments

Use a CUDA-enabled PyTorch environment. HumanEval grading also requires Docker.

```bash
python -m pip install -r requirements.txt
python -m scripts.run_gsm8k
docker build --target humaneval -t proxy-grade-humaneval eval/code
python -m scripts.run_selective_code run --config configs/humaneval_greedy.toml
```

To reproduce HumanEval sampling, set `frozen_from` to the output directory of a completed local greedy run. [Sampling configuration](configs/humaneval_sampling_pass5.toml)

### Controlled HumanEval sampling latency

From WSL, run the following commands to start the experiment. After an interruption, use the same tmux command to warm up all seven methods and resume at the first unsaved answer.

```bash
cd ~/projects/proxy-tuning
~/envs/pytorch/bin/python -m scripts.run_controlled_latency plan
tmux new-session -d -s humaneval-controlled-latency-sampling -c "$PWD" 'set -o pipefail; ~/envs/pytorch/bin/python -u -m scripts.run_controlled_latency run 2>&1 | tee -a results/selective-code/humaneval/controlled-latency-sampling/humaneval-controlled-latency-sampling.log'
tail -f results/selective-code/humaneval/controlled-latency-sampling/humaneval-controlled-latency-sampling.log
```

To regenerate tables and figures from the completed run, use `~/envs/pytorch/bin/python -m scripts.run_controlled_latency report`.
