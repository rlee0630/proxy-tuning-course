# Confidence-Adaptive Proxy Tuning

Qwen2.5-3B Base가 불확실한 토큰에서만 Qwen2.5-0.5B-Instruct와 Qwen2.5-0.5B Base를 호출하는 GSM8K 실험이다. WSL2의 RTX 5070 Ti 16GB 한 장에서 Full Proxy 대비 정확도와 문항당 추론 시간을 비교한다.

GSM8K 전체 1,319문항에서 Large-only가 정확도 63.68%, 문항당 4.373초로 가장 좋은 결과를 냈다. Top-1 probability gate는 Full Proxy 대비 정답 수가 542개에서 545개로 바뀌었고, 평균 추론 시간은 6.709초에서 5.598초로 16.56% 줄었다.

## WSL2에서 실행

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
