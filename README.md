# Confidence-Adaptive Proxy Tuning

WSL2의 RTX 5070 Ti 16GB 한 장에서 Qwen2.5-3B Base가 불확실한 토큰에서만 두 보조 모델을 호출할 때의 성능과 실제 생성 시간을 비교한다. HumanEval·DS-1000에는 Coder-0.5B Base를, GSM8K에는 0.5B-Instruct를 Expert로 사용한다.

GSM8K 전체 1,319문항에서 Large-only가 정확도 63.68%, 문항당 4.373초로 가장 좋은 결과를 냈다. Top-1 probability gate는 Full Proxy 대비 정답 수가 542개에서 545개로 바뀌었고, 평균 추론 시간은 6.709초에서 5.598초로 16.56% 줄었다.

## 코드 생성 실험 · HumanEval / DS-1000

축소 모델 조합은 Qwen2.5-3B Base, Qwen2.5-Coder-0.5B Base, Qwen2.5-0.5B Base다. [실험 설정](configs/selective_code.toml)에서 데이터셋, 지표, seed, 샘플 수, 온도, top-p, 생성 길이, 호출 예산, 분할 비율과 문제 수를 선택한다. CLI 옵션이 TOML보다 우선한다. 실험별 출력 폴더에는 모델·데이터 revision, 설정과 구현 파일 해시가 들어간다. 아래 GSM8K 결과는 별도 실험이다.

### 실행 선택

DS-1000 sampling/pass@5는 200문제의 저장된 분할로 실행한다. 중단 후 같은 tmux 시작 명령을 다시 실행하면 저장된 답안, 채점 결과, 동결된 임계값에서 이어진다.

```bash
cd ~/projects/proxy-tuning
~/envs/pytorch/bin/python -m scripts.run_selective_code plan --config configs/ds1000_sampling_pass5.toml
tmux new-session -d -s ds1000-sampling-pass5 'set -o pipefail; sg docker -c "HF_HUB_OFFLINE=1 ~/envs/pytorch/bin/python -u -m scripts.run_selective_code run --config configs/ds1000_sampling_pass5.toml" 2>&1 | tee -a results/ds1000-sampling-pass5.log'
tail -f results/ds1000-sampling-pass5.log
```

HumanEval sampling/pass@5는 저장된 greedy 분할·임계값을 사용한다. 아래 명령은 새 tmux 세션과 로그를 사용하며 중단 후 같은 시작 명령으로 저장된 답안과 채점에서 재개한다.

```bash
cd ~/projects/proxy-tuning
~/envs/pytorch/bin/python -m scripts.run_selective_code plan --config configs/humaneval_sampling_pass5.toml
tmux new-session -d -s humaneval-sampling-pass5 'set -o pipefail; sg docker -c "HF_HUB_OFFLINE=1 ~/envs/pytorch/bin/python -u -m scripts.run_selective_code run --config configs/humaneval_sampling_pass5.toml" 2>&1 | tee -a results/humaneval-sampling-pass5.log'
tail -f results/humaneval-sampling-pass5.log
```

HumanEval greedy/pass@1은 아래 명령으로 실행한다. 공통 기준선에 이어 엔트로피, 최대 확률 기반, 상위 두 확률 차이, Rényi 순으로 보정·동결·test를 진행하고 결과표와 그림을 저장한다.

```bash
cd ~/projects/proxy-tuning
~/envs/pytorch/bin/python -m scripts.run_selective_code plan --config configs/humaneval_greedy.toml
mkdir -p results
tmux new-session -d -s humaneval-greedy 'set -o pipefail; sg docker -c "~/envs/pytorch/bin/python -u -m scripts.run_selective_code run --config configs/humaneval_greedy.toml" 2>&1 | tee -a results/humaneval-greedy.log'
tail -f results/humaneval-greedy.log
```

진행 중인 세션은 `tmux attach -t humaneval-greedy`로 연다. 중단되어 세션이 종료됐다면 같은 시작 명령을 다시 실행한다. 저장된 답안·채점·동결값을 재사용하며 결과는 `results/selective-code/humaneval/greedy/`에 모인다. 기존 sampling/pass@10은 `configs/selective_code.toml`을 사용한다.

WSL에서 `source ~/envs/pytorch/bin/activate` 후 저장소 루트에서 실행한다. 기본 명령과 `plan`은 GPU, 다운로드, 채점, 결과 파일 생성 없이 계획만 출력한다.

```bash
python -m scripts.run_selective_code plan
opts=(--datasets humaneval --metrics entropy --seeds 42 --calibration-limit 8 --test-limit 20)
python -m scripts.run_selective_code plan "${opts[@]}"
python -m scripts.run_selective_code --help
```

| 선택 | 값 또는 기본값 |
|---|---|
| `--datasets` | `humaneval ds1000`. 각 데이터셋에서 별도로 보정·동결 |
| `--metrics` | `entropy least_confidence probability_gap renyi2`. 각각 Shannon entropy, `1−p₁`, `1−(p₁−p₂)`, `−log Σp²` |
| `--seeds` | test seed 목록. 기본 `42 43 44`. 별도 split seed 42와 calibration seed 123 |
| `--target-rates` | 기본 `0.10 0.25 0.50 0.75 0.90` |
| `--matched-rates` | 기본 `0.50`. 보정에서 관측한 실제 호출률이 지정값에 가장 가까운 후보도 지표별로 동결한다. TOML에서 `[]` 또는 CLI에서 값 없는 `--matched-rates`로 끌 수 있다 |
| `--samples`, `--temperature`, `--top-p`, `--max-new-tokens`, `--alpha` | 문제·seed당 20회, 0.8, 0.95, 512, 1. pass@10을 위해 샘플 수는 최소 10 |
| `--calibration-limit`, `--test-limit` | 분할 후 사용할 최대 문제 수. 0은 전체 |
| `--diagnostic-tasks`, `--rollout-pairs` | 동일-prefix 분석용 test 문제 수 10, 선택적 후속 생성 쌍 수 0 |
| `--output` | 기본 `results/selective-code`. 각 데이터셋/설정 해시별 폴더를 사용 |

### 채점 환경

HumanEval은 함수 몸체와 공식 테스트를 결합하고, DS-1000은 공식 completion 프롬프트와 각 문제의 `test_execution`, 제공된 경우 `test_string`을 사용한다. 후보 코드 한 개마다 네트워크와 호스트 볼륨이 없는 CPU 컨테이너를 새로 띄운다. DS-1000 이미지는 공식 환경에 맞춘 Python 3.10 및 별도 과학 계산 패키지를 사용한다. Docker CLI와 데몬이 연결된 환경에서 **사용할 데이터셋의 이미지만** 한 번 빌드한다. [HumanEval](https://github.com/openai/human-eval) · [DS-1000 평가 환경](https://github.com/xlang-ai/DS-1000)

```bash
docker build --target humaneval -t proxy-grade-humaneval eval/code
docker build --target ds1000 -t proxy-grade-ds1000 eval/code
```

### 실험을 시작할 때

위 `opts` 배열을 그대로 사용하면 HumanEval 일부와 entropy만 선택한다. 전체 PDF 조건은 `opts=()`로 선택할 수 있다. 가중치·데이터는 해당 단계의 첫 실행 때 Hugging Face에서 받는다.

```bash
python -m scripts.check_qwen --code                     # 실제 GPU 모델·gate 극단값·cache 확인
python -m scripts.run_selective_code prepare "${opts[@]}"    # 문제 snapshot, 분할, 라이브러리별 개수
python -m scripts.run_selective_code calibrate "${opts[@]}"  # 기준선, 후보 실행·채점, 동결
python -m scripts.run_selective_code test "${opts[@]}"       # 동결된 방법 + 세 기준선
python -m scripts.run_selective_code report "${opts[@]}"     # CSV, 그림, CI
python -m scripts.run_selective_code diagnose "${opts[@]}"   # 동일 prefix와 확신한 실패 분석
```

- `run`은 보정부터 진단까지 순서대로 실행한다. 기준선만 먼저 보고 싶으면 `baselines --methods large_only expert_only full_proxy`를 사용한다. 완료한 기준선의 pass@10과 실측 시간은 `baselines.csv`에 저장된다. `expert_only` 단독 선택 시 Coder 가중치만 로딩한다.
- Docker가 없는 생성 머신에서는 `calibrate --defer-grading` 또는 `test --defer-grading`으로 샘플을 먼저 보관한다. 채점 환경에서 같은 출력 폴더·설정·소스 버전으로 해당 명령을 플래그 없이 재개하면 저장된 샘플만으로 채점할 수 있다. test 생성은 calibration 채점과 동결 이후에 가능하다.
- `samples.sqlite3`에 각 생성의 원문·후처리 코드·토큰 ID·시간·호출/처리량을 먼저 커밋하고, 채점 결과를 별도로 커밋한다. 같은 디렉터리에서 같은 명령을 재실행하면 누락된 작업을 이어간다. GPU/추론 라이브러리와 채점 이미지 ID는 기록한 환경과 대조한다. 출력 폴더 안의 데이터나 DB를 직접 편집하지 않는다.

### 측정과 해석

문제 단위로 calibration 20%, test 80%를 분리한다. DS-1000은 라이브러리별 비율을 반영한다. 기본 분할은 HumanEval 33/131, DS-1000 200/800이며 test 점수의 분모는 각각 131문제와 800문제다. 모든 모델은 동일한 토큰 ID와 코드 프롬프트를 사용한다. Gate는 temperature/top-p 적용 전 base 분포에서 계산한다. ON이면 proxy 결합 후, OFF이면 base logits에서 샘플링한다. 동일 문제·seed·샘플에는 비교군 공통 난수 시드를 주고 실행 순서를 섞는다. EOS와 데이터셋별 종료 문자열 및 코드 필터는 [프로토콜](eval/code/protocol.py)에 있다.

보정 단계에서는 저장한 base 샘플의 토큰을 재생해 지표값을 기록한다. 지표마다 목표 호출률에 해당하는 분위수를 구한 뒤 각 후보를 실제로 생성·채점한다. Full 대비 pass@10이 0.02 이내로 떨어진 후보와 더 높은 후보 중 생성 총시간이 가장 짧은 임계값 하나를 지표별로 동결한다. 적격 후보가 없으면 `frozen.json`의 `primary`에 해당 지표를 `null`로 기록한다. `matched`에는 지정한 공통 호출률에 실제 보정 호출률이 가장 가까운 후보를 저장한다. 두 기준에서 같은 후보를 골랐으면 test에서는 한 번만 생성한다. test 표에는 각 후보의 역할과 test에서 실제로 관측한 호출률을 함께 기록한다.

문제당 n개 중 c개가 통과하면 pass@10은 `1 − C(n−c,10)/C(n,10)`이고 문제별 값을 평균한다. 생성 시간에 공통 프롬프트 처리, gate, catch-up, 샘플링, 디코딩을 포함한다. 모델 로딩, warm-up, DB 기록, 재생 진단, Docker 실행과 채점은 제외한다. `calibration.csv/png`에는 후보별 곡선과 실제 호출률, `test-by-seed.csv`에는 seed별 pass@10·Full 대비 차이/paired 95% CI·속도·세 모델 forward 호출 수와 보조 처리 토큰이 들어간다. `test-summary.csv`, `test.png`, `decision.json`은 seed 평균 및 속도비를 제공한다. 문제별 seed 평균을 paired bootstrap하며, seed 간 표준편차를 별도로 보고한다. 최종 기준은 차이의 CI 하한이 −0.02보다 높고 속도비가 1보다 큰지다.

`diagnose`는 고정 선택한 문제에서 각 seed의 첫 base 샘플을 정확한 토큰 ID로 재생한다. `prefixes.csv`에 base와 proxy의 top-1 변화, total variation 거리, 불확실성을 기록한다. `confidence-and-outcomes.csv`에는 실제 코드, 성공·실패, 길이, 낮은 불확실성 토큰 비율과 같은 문제·seed의 나머지 샘플 통과율을 저장한다. 지표마다 확신한 토큰 비율이 높은 실패 사례부터 볼 수 있다. `rollout_pairs > 0`이면 이 샘플의 중간 prefix에서 base/Full 후속 생성을 같은 난수로 짝지어 `paired-rollouts.csv`를 만든다. 진단 시간은 본평가 latency와 별개다.

Drive에 보존하려면 연결된 Drive 디렉터리를 `export "${opts[@]}" --archive-dir "/실제/Drive/경로"`에 지정한다. 로컬 디렉터리도 가능하다. 이 단계는 설정·체크포인트 revision·문제 snapshot·분할·샘플·채점·CSV·그림을 tar.gz로 보존한다. 실행 중 DB는 WSL의 로컬 디스크에 둔다.

## 기존 GSM8K 실험을 WSL2에서 실행

프로젝트 루트에서 기존 `~/envs/pytorch` 환경을 사용한다. 이 환경에서 확인한 버전은 Python 3.12.3, PyTorch 2.11.0+cu128이다. 첫 실행에는 PyPI와 Hugging Face에 접근할 수 있어야 한다. 모델과 데이터의 revision은 코드에 고정되어 있고 Hugging Face 기본 캐시는 WSL의 `~/.cache/huggingface`다.

```bash
cd ~/projects/proxy-tuning
source ~/envs/pytorch/bin/activate
nvidia-smi
python -m pip install -r requirements.txt
python -m scripts.check_qwen && python -m scripts.run_gsm8k
```

마지막 명령은 계획서 6절의 세 가지 GPU 확인을 통과하면 pilot을 시작한다. pilot만 실행하려면 `python -m scripts.run_gsm8k --pilot-only`를 사용한다. 이후 같은 설정으로 `python -m scripts.run_gsm8k`를 실행하면 완료한 문항의 측정치를 재사용한다.

## 생성과 캐시

세 모드 모두 BF16, SDPA, batch size 1, greedy 생성, 최대 256토큰을 사용한다. Base 두 모델에는 같은 질문과 `Answer:` 접두사를 주고 Instruct에는 공식 채팅 템플릿의 assistant 시작 위치에 `Answer:`를 붙인다. Large tokenizer의 유효한 토큰과 ID가 다른 두 모델에도 있는지 로딩 시 검사한다. 이후 생성 토큰은 세 모델이 공유한다. 모든 모드가 `<|endoftext|>` 또는 `<|im_end|>`에서 종료한다.

| 모드 | 다음 토큰 결정 |
|---|---|
| `large_only` | Large만 forward한다. 단독 실행 시 작은 모델을 로딩하지 않는다. |
| `full_proxy` | 매 토큰에서 FP32로 `large + α × (expert − anti)`를 계산한다. 기본 α는 1이다. |
| `adaptive_proxy` | Large의 top-2 logit margin 또는 top-1 확률이 임계값보다 작거나, entropy가 임계값보다 클 때 선택한 gate가 켜진다. |

OFF에서는 작은 모델의 KV cache를 그대로 둔다. 다음 ON에서는 모델별 커서 이후의 생성 토큰을 한 번의 causal forward에 넣고 마지막 위치의 logits를 취한다. 첫 ON이 늦으면 그 모델의 프롬프트도 함께 넣는다. 끝까지 OFF인 꼬리 구간에는 catch-up 비용이 없다. [원본 Proxy Tuning 생성 루프](https://github.com/alisawuffles/proxy-tuning/blob/main/modeling/dexperts.py) · [사용한 Transformers 버전의 Qwen2 forward](https://github.com/huggingface/transformers/blob/v5.24.0/src/transformers/models/qwen2/modeling_qwen2.py)

`scripts.check_qwen`은 짧은 실제 GPU 생성으로 다음 세 가지를 확인한다.

1. Large-only와 Full Proxy가 각 12토큰을 생성한다.
2. Margin gate를 항상 ON/OFF로 설정했을 때 각 기준 모드와 생성 ID 및 작은 모델의 처리 토큰 수가 일치한다.
3. OFF에서 시작한 뒤 ON으로 전환하고 중간에도 두 토큰을 건너뛴다. 두 작은 모델에 전달된 실제 토큰 ID와 길이를 확인하고, 각 ON 위치에서 전체 유효 vocabulary의 logits를 같은 prefix의 순차 계산과 비교한다. RTX 5070 Ti에서 독립적인 BF16 전체-prefix 재계산과 순차 계산 사이의 최대 절대 차이는 0.374였다. 이를 반영해 BF16 검증의 절대 허용치를 0.25에서 0.375로 조정했고 상대 허용치는 0.015625로 유지했다. BF16 top-1 일치를 확인하고, 같은 입력을 FP32로 재생해 모든 logit의 절대 오차가 0.0001 이하인지도 확인한다. 실제 catch-up의 최대 절대 오차는 Expert에서 BF16 0.28125, FP32 0.0000136이었고 Anti-Expert에서 BF16 0.20703, FP32 0.0000110이었다.

## GSM8K 평가

- **Calibration**은 seed 42로 뽑은 train 16문항의 Large-only 생성 경로를 사용한다. 각 지표의 토큰별 분포에서 기본 ON 목표 50%에 해당하는 분위수를 정하고 임계값을 고정한다. 동점과 생성 경로 차이 때문에 실제 ON 비율은 달라질 수 있다.
- **Pilot**은 test 앞 50문항에서 두 기준 모드와 세 gate를 비교한다. `--pilot-size`로 50~100을 지정할 수 있다. 원본 평가 방식에 따라 다음 질문이나 코멘트 앞에서 출력을 자르고 마지막 숫자를 읽는다. 쉼표를 정리하고 부호와 소수점을 보존해 gold의 `####` 뒤 숫자와 비교한다. [원본 GSM 평가](https://github.com/alisawuffles/proxy-tuning/blob/main/eval/gsm/run_eval.py) · [GSM8K 데이터](https://huggingface.co/datasets/openai/gsm8k)
- **시간 측정**은 각 방식의 CUDA warm-up 후 시작한다. 문항마다 실행 순서를 순환시키고 GPU를 동기화해 프롬프트 토큰화부터 출력 디코딩까지의 벽시계 시간을 잰다. 모델 로딩과 채점은 측정 구간 밖이다. 같은 test 5문항에서 EOS를 무시하고 64토큰씩 생성한 시간도 비교한다.
- **전체 평가**는 적격 gate 중 pilot의 평균 task latency가 가장 짧은 한 가지와 두 기준 모드를 대상으로 한다. 적격 조건은 Full Proxy보다 task와 고정 길이 평균 시간이 모두 짧고, pilot 정답 수 차이가 한 문항 이내이거나 더 높은 것이다. 적격 gate가 없으면 pilot에서 종료한다. 전체 1,319문항 결과와 선택에 쓰인 pilot을 제외한 나머지 문항 결과를 함께 출력한다.

`results/gsm8k/gsm8k.jsonl`에는 설정, train 임계값, 문항별 예측, 실제 시간, 생성 토큰 수, ON 횟수, 두 작은 모델의 처리 토큰 합계(프롬프트 포함), catch-up 시간이 기록된다. Catch-up 시간은 OFF 직후 ON에서 두 작은 모델이 누락분과 현재 입력을 함께 처리한 CUDA event 구간이다. 첫 ON이 지연됐다면 프롬프트 처리도 포함한다. 출력 표에는 문항당 시간과 Full 대비 speedup, 전체 생성 토큰 기준 ON 비율이 표시된다. 정확도–latency 그림은 같은 폴더의 `accuracy-latency.png`에 저장된다.

## RTX 5070 Ti 측정 결과

### 전체 평가

| 전체 test 방식 | 정답 / 1,319 | 정확도 | 초/문항 | Full 대비 배속 | ON 비율 | 작은 모델 입력 토큰/문항 | Catch-up 초/문항 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Large-only | 840 | 63.68% | 4.373 | 1.534× | 0% | 0.0 | 0 |
| Full Proxy | 542 | 41.09% | 6.709 | 1.000× | 100% | 551.5 | 0 |
| Top-1 probability | 545 | 41.32% | 5.598 | 1.198× | 53.24% | 549.8 | 0.690 |

Full과 top-1 gate는 같은 475문항을 맞혔다. Top-1만 맞힌 문항은 70개, Full만 맞힌 문항은 67개여서 순차이는 3개였다. Gate 선택에 쓴 앞 50문항을 제외해도 Large-only는 815/1,269 (64.22%, 4.264초), Full은 517/1,269 (40.74%, 6.517초), top-1은 520/1,269 (40.98%, 5.423초)였다.

이 모델·프롬프트 조합에서는 두 Proxy 방식 모두 Large-only보다 정확도가 낮았다. 예를 들어 첫 test 문항에서 Full은 풀이에 `9 × $2 = $18`을 쓴 뒤 최종 답을 `$48`로 바꿨고, Large-only는 18을 답했다. 채점기는 세 방식 모두 같은 규칙으로 마지막 숫자를 추출했다. [문항별 출력과 실측치](results/gsm8k/gsm8k.jsonl) · [정확도–시간 그림](results/gsm8k/accuracy-latency.png)

### Pilot

GSM8K test 앞 50문항에서 top-1 probability gate는 Full Proxy와 같은 25문항을 맞히면서 문항당 시간을 11.581초에서 10.036초로 줄였다. 같은 길이로 64토큰씩 생성한 비교에서도 2.920초에서 2.679초로 줄었다. Large-only도 25문항을 맞혔고 문항당 시간이 가장 짧았다.

| Pilot 방식 | 정답 / 50 | 초/문항 | Full 대비 배속 | ON 비율 | 작은 모델 입력 토큰/문항 | Catch-up 초/문항 | 고정 64토큰 초/문항 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Large-only | 25 | 7.145 | 1.621× | 0% | 0.0 | 0 | 1.527 |
| Full Proxy | 25 | 11.581 | 1.000× | 100% | 540.8 | 0 | 2.920 |
| Margin | 21 | 9.855 | 1.175× | 53.36% | 544.5 | 1.164 | 2.781 |
| Entropy | 23 | 9.231 | 1.255× | 52.93% | 542.7 | 1.063 | 2.769 |
| Top-1 probability | 25 | 10.036 | 1.154× | 53.32% | 540.9 | 1.157 | 2.679 |

Train에서 정한 임계값은 margin 6.625, entropy 0.020774 nats, top-1 확률 0.997579였다. Top-1 gate는 생성 단계의 53.32%에서 작은 모델을 호출했다. 다음 ON 때 이전 토큰을 일괄 처리해 두 작은 모델이 읽은 토큰 수는 Full과 비슷했다. Pilot 중 Full Proxy 처리량은 첫 5문항 약 6토큰/초, 11~15번째 문항 약 25토큰/초로 변동했다. 표에는 같은 GPU에서 실행 순서를 순환시킨 실측 평균을 사용했다.

이 작업 폴더에는 시작 시 계획서만 있었다. Qwen 구현과 GSM8K 채점기는 공개된 업스트림 소스를 참고해 작성했다. 수정된 업스트림 코드를 공개 배포하기 전에는 원본 라이선스와 저자 허가를 확인해야 한다. [원본 저장소](https://github.com/alisawuffles/proxy-tuning)
