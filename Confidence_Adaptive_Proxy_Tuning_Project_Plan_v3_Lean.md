# Confidence-Adaptive Proxy Tuning

> **자연어처리개론 프로젝트 — 간소화된 구현 계획서 (v3)**  
> **목표:** Large LM이 불확실한 토큰에서만 Proxy Tuning을 적용해 **Full Proxy의 성능을 최대한 유지하면서 실제 추론 시간(latency)을 줄일 수 있는지** 실험한다.  
> **환경:** Windows 데스크탑의 **WSL2 Ubuntu**, RTX 5070 Ti 16GB × 1, Codex CLI  
> **구현 출발점:** [원논문 GitHub](https://github.com/alisawuffles/proxy-tuning) / [논문](https://openreview.net/pdf?id=dribhnhm1i)  
> **원칙:** **작게 구현 → 바로 실행 → 오류가 생기면 디버깅.** 긴 사전 검증, Audit 보고서, CI, PR 승인 단계는 생략한다.

## 1. 구현 범위

**1차 필수 목표(MVP)**

1. 기존 `modeling/dexperts.py`의 Proxy Tuning 수식을 참고해 **Qwen2.5 3B + 0.5B + 0.5B**에서 `large_only`, `full_proxy`, `adaptive_proxy` 세 모드를 실행한다.
2. Large Model의 **Top-1/Top-2 logit margin, entropy, top-1 probability**로 토큰별 gate를 결정한다.
3. Proxy가 꺼진 토큰에서는 작은 모델 forward를 생략하고, 다시 필요할 때 **KV cache catch-up**으로 누락 토큰을 반영한다.
4. **GSM8K**에서 정확도, 실제 추론 시간, Proxy 사용 비율을 비교한다.

**시간이 남을 때만:** TruthfulQA 추가 평가, GSM 전용 Expert LoRA 학습, 7B(4-bit) 확장, block/hysteresis gate. AlpacaFarm·ToxiGen·TriviaQA는 최초 구현 범위에서 **제외**한다.

## 2. 실행 환경: WSL2 + Codex

모든 명령은 **WSL2 Ubuntu 터미널**에서 실행한다. Python, 캐시, Git 프로젝트는 `/mnt/c/...`가 아니라 Linux 홈 디렉터리(`~/projects/...`)에 둔다. Windows에 설치된 NVIDIA 드라이버를 사용하며 WSL2 안에 별도 NVIDIA 드라이버를 설치하지 않는다.

```bash
# WSL2 Ubuntu 터미널
nvidia-smi
python3 --version

mkdir -p ~/projects
cd ~/projects
git clone https://github.com/alisawuffles/proxy-tuning.git
cd proxy-tuning
git switch -c feat/confidence-adaptive

# Codex CLI가 WSL2에 설치되어 있으면
codex
```

- Codex가 **WSL2 Linux 내부**에서 실행하도록 한다. VS Code를 사용한다면 WSL 창에서 해당 폴더를 연다.
- Python 가상환경(`.venv`)을 만들고 RTX 5070 Ti에 호환되는 **PyTorch/CUDA/Transformers** 버전을 선택한다. 원본의 오래된 `requirements.txt`를 그대로 설치하지 않는다.
- 시스템 전역 Python, Windows 설정, 전역 shell 설정은 불필요하게 변경하지 않는다.
- 로컬 Git으로 수정 사항을 관리한다. **원격 push는 요청 전까지 하지 않는다.** 원본 저장소의 코드 라이선스/공개 재배포 허용 여부가 명확하지 않으므로, 수정된 원본 코드의 공개 게시 전 권한을 확인한다.

## 3. 모델·체크포인트

| 역할 | 1차 사용 모델 | 비고 |
|---|---|---|
| Large | [`Qwen/Qwen2.5-3B`](https://huggingface.co/Qwen/Qwen2.5-3B) | Base, BF16 우선 |
| Anti-Expert | [`Qwen/Qwen2.5-0.5B`](https://huggingface.co/Qwen/Qwen2.5-0.5B) | Base, BF16 |
| Expert | [`Qwen/Qwen2.5-0.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) | 공식 instruction-tuned 모델, **추가 학습 불필요** |
| 확장 Large | [`Qwen/Qwen2.5-7B`](https://huggingface.co/Qwen/Qwen2.5-7B) | 여력 있을 때 **4-bit** |

3B + 0.5B × 2의 BF16 **가중치만 약 8GB** 수준이므로 16GB VRAM에서 먼저 시도한다. 실제 사용량에는 KV cache와 런타임 오버헤드가 추가된다. 7B BF16 조합은 메모리상 비현실적이므로 7B 확장 시 Large만 4-bit로 로딩한다.

**데이터셋별 Expert 전략**

- **Instruction-tuning 트랙(기본):** 0.5B-Instruct를 그대로 사용하고 GSM8K에서 평가한다. GSM8K·TruthfulQA·AlpacaFarm·ToxiGen은 원논문의 이 트랙에서 주로 **평가용**이므로 평가셋마다 Expert를 새로 학습할 필요는 없다.
- **GSM task-specific 트랙(선택):** 공개 [`liangyue36/qwen2.5-0.5b-gsm8k-posttraining`](https://huggingface.co/liangyue36/qwen2.5-0.5b-gsm8k-posttraining)의 **SFT variant**를 후보로 확인한다. 학습 데이터·체크포인트 구조·평가셋 유출 가능성이 불명확하면 사용하지 않고 직접 학습한다. GRPO 등 추가 학습이 섞인 모델을 원논문의 순수 SFT와 동일하게 취급하지 않는다.
- **직접 학습이 꼭 필요할 때만:** `Qwen2.5-0.5B`에 `openai/gsm8k` **train split만** 활용해 간단한 LoRA SFT(예: rank 16, 1~2 epoch)를 수행한다. 테스트 split은 학습/threshold 선택에 사용하지 않는다.

## 4. 핵심 방법론

Large / Expert / Anti-Expert의 다음 토큰 logits를 각각 \(z_L,z_+,z_-\)라고 하면 원본 Proxy Tuning은

\[
z_{\mathrm{full}}=z_L+\alpha(z_+-z_-),\qquad\alpha=1\;\text{(기본)}.
\]

Adaptive Proxy는 Large logits만으로 gate \(g_t\in\{0,1\}\)를 정한다.

\[
z_{\mathrm{adaptive},t}=z_{L,t}+g_t\alpha(z_{+,t}-z_{-,t}).
\]

| Uncertainty 지표 | 정의 | Proxy ON 조건 |
|---|---|---|
| **Top-2 logit margin (먼저 구현)** | \(m=z_{(1)}-z_{(2)}\) | \(m<\tau_m\) |
| Entropy | \(H=-\sum_i p_i\log p_i\) | \(H>\tau_H\) |
| Top-1 probability | \(p_{(1)}=\max_i\operatorname{softmax}(z)_i\) | \(p_{(1)}<\tau_p\) |

- `large_only`: Gate OFF, 실제로 Large만 실행한다.
- `full_proxy`: 매 토큰에 작은 모델 두 개를 사용한다.
- `adaptive_proxy`: Large logits에서 uncertainty를 계산하고 조건을 만족할 때만 Proxy를 적용한다.
- 모든 모드는 우선 **greedy decoding, batch size 1, 동일한 prompt/최대 토큰 수/종료 규칙**으로 구현한다.
- **Threshold:** GSM8K train에서 분리한 작은 **calibration set**으로 각 지표의 호출 목표 비율(예: 25%, 50%, 75%)에 맞춰 정한다. **Test 정답으로 threshold를 조절하지 않는다.**
- Entropy/Top-1 probability는 전체 vocabulary의 softmax 또는 logsumexp가 필요할 수 있다. Top-2 logit margin이 구현상 가장 단순하지만 `topk` 역시 무료 연산은 아니다.

### 실제 속도를 높이기 위한 Lazy KV Cache

원본 코드는 매 토큰마다 세 모델을 forward한다. **단순히 Proxy logits 결합만 건너뛰면 추론 시간은 거의 줄지 않는다.**

따라서 gate가 OFF이면 작은 모델 두 개를 실행하지 않고, 다음에 ON이 되면 그동안 생성된 **누락 토큰을 작은 모델별 KV cache에 일괄 반영(catch-up)** 한 후 logits를 계산한다. 모델마다 prefix와 cache 위치가 다를 수 있으므로 각각 관리한다. Qwen Instruct의 chat template과 Base의 prompt 처리는 명시적으로 맞춘다. 세 모델이 사용하는 **토큰 ID·vocabulary가 맞는지** 짧게 확인한다.

**중요:** 정확한 catch-up은 생략된 토큰을 나중에 처리해야 하므로 **Proxy 사용률이 낮다고 FLOPs나 실제 latency가 같은 비율로 줄지는 않는다.** 호출·catch-up 비용을 포함해 직접 측정한다.

## 5. 최소한의 코드 구조

원본 GitHub의 유용한 구현·평가 코드를 먼저 살리고, **필요한 파일만** 추가하거나 수정한다. 아래는 목표 구조이며 실제 저장소에 맞게 더 단순화해도 된다.

```text
proxy-tuning/
├── modeling/
│   ├── dexperts.py           # 기존 Proxy Tuning 참고/필요 부분 수정
│   ├── qwen_proxy.py         # Qwen 모델·공통 생성 루프
│   ├── uncertainty.py        # margin, entropy, top1 probability, gate
│   └── lazy_cache.py         # small-model KV catch-up
├── eval/                     # 기존 평가 코드 필요한 만큼 재사용
├── scripts/
│   ├── run_gsm8k.py          # Large / Full / Adaptive 비교
│   └── train_gsm_lora.py     # 선택: 공개 Expert가 부적합할 때만
├── configs/
│   └── qwen3b.yaml           # model IDs, alpha, gate, max_new_tokens
├── results/                  # gitignore: 생성 결과·측정치
├── README.md                 # 설치·실행법·주요 결과
└── .venv/                    # gitignore
```

새로운 CI, 별도 테스트 패키지, Audit 문서, 복잡한 config 계층, PR별 승인 체계는 **만들지 않는다**. 모델 가중치·Hugging Face 캐시·API 키·큰 결과 파일은 Git에 올리지 않는다.

## 6. 개발 순서 — 바로 구현하고 실행

| 순서 | Codex 작업 | 간단한 완료 기준 |
|---|---|---|
| **1. Qwen Full Proxy** | 원본 `dexperts.py`를 참고해 Qwen 3B+0.5B×2 로딩, `large_only`/`full_proxy` 구현 | 짧은 prompt로 둘 다 실제 생성됨 |
| **2. Uncertainty Gate** | Margin 우선 → Entropy/Top-1 probability 추가 | `adaptive_proxy`가 threshold에 따라 켜지고 꺼짐 |
| **3. Lazy Cache** | OFF 토큰은 small forward 생략, ON에서 누락 토큰 catch-up | 아래 3가지 짧은 확인 통과 |
| **4. GSM8K Pilot** | 50~100문항에서 Large/Full/Adaptive 성능·latency 비교 | 지표별 비교 표가 나옴 |
| **5. 최종 실험** | 유망한 threshold/지표만 GSM8K test 전체 평가 | 정확도–latency 결과 도출 |

**필수 확인은 딱 세 가지** (수십 토큰 수준의 짧은 실행으로 충분):

1. **모델 로딩·생성:** 세 모델이 WSL2 GPU에서 정상 동작한다.
2. **Always-ON/OFF:** Gate 항상 ON은 Full Proxy와, 항상 OFF는 Large-only와 같은 출력을 만든다(동일 설정의 greedy 생성).
3. **OFF→ON cache:** 건너뛴 토큰 후 Proxy를 켰을 때, 동일 prefix를 순차 처리한 기준 결과와 logits가 허용 오차 내에서 일치한다.

이외에는 **문제가 발생하는 시점에만 디버깅**한다. 긴 단위 테스트, CPU mock, 반복 smoke, 별도 QA 보고서 등은 요구하지 않는다.

## 7. 실험과 결과 정리

**우선 평가:** GSM8K test. 처음 50~100개는 개발용 동작 확인/시간 추정에 쓰되, **threshold 선정은 train에서 따로 분리한 calibration 샘플로만** 진행한다. 최종 결과에는 가능한 한 test 전체 1,319개를 사용한다.

**필수 비교:** `Large-only`, `Full Proxy`, `Margin Adaptive`, `Entropy Adaptive`, `Top-1 Probability Adaptive`. 호출 예산을 맞춘 `Random gate`는 구현이 쉬우므로 **여력이 있으면** 한 개만 추가한다. 예산·시간이 부족하면 지표 × threshold 전 조합을 본평가로 돌리지 않고 **pilot에서 좋은 설정만 선택**한다.

**측정할 항목**

- **GSM8K accuracy** (모든 모드에 동일한 정답 추출 로직 적용)
- **실제 end-to-end inference latency** (모델 로딩 시간 제외, prompt 처리부터 생성 종료까지)
- **Speedup vs Full** = Full Proxy latency / Adaptive latency
- **Proxy 사용률** = ON으로 결정된 생성 토큰 비율
- **작은 모델 처리 토큰 수 / catch-up 시간** (호출률과 계산량의 차이 확인)

측정 전 CUDA warm-up을 간단히 하고, 시간을 잴 때 GPU 작업 완료를 동기화한다. 출력 길이가 다르면 latency가 달라질 수 있으므로 **실제 task latency**와 함께 동일 길이로 생성한 간단한 **fixed-length 속도 비교**도 남긴다. 결과는 CSV/JSONL 한 개와 accuracy–latency 그림 한 장 정도면 충분하다.

| Method | Accuracy ↑ | Avg latency ↓ | Speedup vs Full ↑ | Proxy ON % |
|---|---:|---:|---:|---:|
| Large-only | — | — | — | 0 |
| Full Proxy | — | — | 1.00× | 100 |
| Adaptive (Margin) | — | — | — | — |
| Adaptive (Entropy) | — | — | — | — |
| Adaptive (Top-1 prob.) | — | — | — | — |

**평가 주의:** Full Proxy가 Large-only보다 유의미하게 낫지 않다면, 먼저 prompt 구성과 Expert의 적합성을 확인한다. 그 후 필요하면 GSM task-specific Expert를 시도한다. Full Proxy 성능 개선이나 Adaptive의 속도 개선을 미리 가정하지 않는다. TruthfulQA의 MC likelihood 평가는 생성 기반 token gate와 다른 작업이므로 확장할 경우 별도 방법을 정한다.

## 8. Codex 시작 지시문 (복사해서 사용)

> 이 저장소는 [alisawuffles/proxy-tuning](https://github.com/alisawuffles/proxy-tuning)을 바탕으로 하는 수업 프로젝트다. 이 계획서를 읽고 **WSL2 Ubuntu 내부에서** 구현해라. GPU는 **RTX 5070 Ti 16GB 한 장**이다. 원본 `modeling/dexperts.py`의 Proxy Tuning 핵심 수식과 사용 가능한 평가 코드를 최대한 활용하되, Qwen2.5-3B Base + Qwen2.5-0.5B Base + Qwen2.5-0.5B-Instruct가 실행되도록 최신 호환 환경을 구성해라. 먼저 `large_only`와 `full_proxy`를 실행하고, Large logits 기반 margin/entropy/top-1 probability gate를 추가한 후, 작은 모델 forward를 생략하고 필요 시 정확히 따라잡는 Lazy KV Cache를 구현해라. **단계별로 바로 코드를 실행해 디버깅하고, 이 계획서 6절의 짧은 필수 확인 세 개 외에는 대량 테스트·Audit 문서·PR 절차·CI를 만들지 마라.** GSM8K 50~100문항 pilot에서 정확도와 실제 latency를 비교하고, 유망한 방식만 전체 평가해라. 기존 파일 구조를 가급적 유지하고 과도한 리팩터링을 피하라. Git 변경은 로컬에서 관리하고 요청 없이 원격 push하거나 시스템 전역 설정을 변경하지 마라. 원본 코드의 재배포 권한이 불명확하므로 수정된 업스트림 코드를 공개 배포하기 전에 라이선스·허가를 확인하라.

---

**참고:** [논문](https://openreview.net/pdf?id=dribhnhm1i) · [원본 코드](https://github.com/alisawuffles/proxy-tuning) · [GSM8K](https://huggingface.co/datasets/openai/gsm8k) · [Qwen2.5-3B](https://huggingface.co/Qwen/Qwen2.5-3B)
