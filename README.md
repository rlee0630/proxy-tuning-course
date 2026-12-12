# Selective Proxy-Tuning

기본 모델이 다음 토큰을 예측하기 어려울 때만 두 보조 모델로 예측을 보정하는 방법이다. 모든 토큰을 보정하는 Full Proxy와 비교해 정확도와 생성 시간이 어떻게 달라지는지 평가했다. [원논문](https://arxiv.org/abs/2401.08565)

기본 모델은 Qwen2.5-3B, Anti-expert는 Qwen2.5-0.5B다. Expert로는 수학 문제에 Qwen2.5-0.5B-Instruct를, 코드 생성에 Qwen2.5-Coder-0.5B를 사용했다. 보정을 건너뛴 동안의 토큰은 다음 보조 모델 호출 때 한꺼번에 처리해 KV 캐시를 갱신한다.

## 실험 결과

| 평가 | 선택 기준 | Base-only 점수 | Full Proxy 점수 | Selective 점수 | 평균 생성 시간 (Full → Selective) |
|---|---|---:|---:|---:|---:|
| GSM8K 정확도 | Top-1 확률 | 63.68% | 41.09% | 41.32% | 6.709 → 5.598초/문항 |
| HumanEval greedy pass@1 | Entropy | 38.17% | 23.66% | 35.11% | 1.597 → 0.986초/답안 |
| HumanEval sampling pass@5 | Entropy | 60.31% | 43.51% | 53.44% | 2.985 → 1.394초/답안 |

세 평가 모두 Base-only의 점수가 가장 높았다. 선택적 보정의 효과는 Full Proxy를 기준으로 비교했다.

- **GSM8K**에서는 1,319문항 중 정답이 542개에서 545개로 늘었고, 문항당 생성 시간이 16.56% 줄었다. [결과 그래프](results/gsm8k/accuracy-latency.png)
- **HumanEval**에서는 33문항으로 보정한 네 지표의 임계값을 greedy와 sampling에 공통으로 적용해 같은 131문항에서 평가했다. 문제당 5개 답안을 생성한 sampling에서 Entropy는 pass@5를 9.92%p 높이고 답안당 생성 시간을 53.29% 줄였다. 선택 방식 중 최고 pass@5는 Probability gap의 54.20%였다. [Greedy 결과](results/selective-code/humaneval/greedy/b9d58c8303044435/test-summary.csv) · [Sampling 결과](results/selective-code/humaneval/sampling-pass5/6b66b601f22f9de7/test-summary.csv)

**DS-1000**은 200문항을 보정용 40문항과 테스트용 160문항으로 나누어 pass@5를 평가 중이다. [실험 설정](configs/ds1000_sampling_pass5.toml)

## 실행

CUDA용 PyTorch 환경에서 아래 명령을 실행한다. HumanEval 채점에는 Docker가 필요하다.

```bash
python -m pip install -r requirements.txt
python -m scripts.run_gsm8k
docker build --target humaneval -t proxy-grade-humaneval eval/code
python -m scripts.run_selective_code run --config configs/humaneval_greedy.toml
```

HumanEval sampling을 재현할 때는 `frozen_from`을 완료된 로컬 greedy 실행의 결과 디렉터리로 지정한다. [Sampling 설정](configs/humaneval_sampling_pass5.toml)
