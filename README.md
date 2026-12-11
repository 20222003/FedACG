# FedACG 재현과 Wi-Fi 실측 기반 참여 규모별 통신 시간 분석

**사물인터넷 Project 2 (KCI 도전)** · 한밭대학교 · 오전반 7팀 *피도 안 마른* (이풍은 · 이시연 · 유정현)

이 저장소는 CVPR 2024 논문 **FedACG**의 공식 코드([geehokim/FedACG](https://github.com/geehokim/FedACG), commit `62b6e95`)를 fork해서, 무료 Google Colab에서 돌아가도록 고치고 FedAvg와 4가지 설정에서 비교한 기록입니다. 여기에 Wi-Fi 송수신 실측을 더해, 라운드 수만으로는 알 수 없는 **참여 클라이언트 수별 누적 통신 시간**을 비교했습니다. 원본 README는 [README_original.md](README_original.md)에 그대로 남겨 두었습니다.

**주제:** IoT 연합학습에서 라운드당 참여 클라이언트 수(5개 vs 10개)를 정할 때, 목표 정확도까지의 라운드 수와 공유 Wi-Fi 링크의 라운드당 송수신 시간을 함께 고려하면 결론이 어떻게 달라지는가

**논문:** 「Wi-Fi 송수신 실측을 이용한 IoT 연합학습의 참여 규모별 통신 시간 분석」 (한국전기전자학회 논문지 템플릿)

| 구분 | 논문 |
|---|---|
| 구현체 논문 | Kim, Kim, Han. *Communication-Efficient Federated Learning with Accelerated Client Gradient.* CVPR 2024. [arXiv:2201.03172](https://arxiv.org/abs/2201.03172) |
| 서베이 논문 | Chen et al. *When Federated Learning Meets Privacy-Preserving Computation.* ACM Computing Surveys 56(12), 2024. [doi:10.1145/3679013](https://doi.org/10.1145/3679013) |

## 핵심 결과

**1) FedACG 재현.** 원 논문 설정(CIFAR-100, Dirichlet α=0.3, 참여율 5%)에서 FedACG의 최종 정확도는 **58.2%**, FedAvg는 **42.2%**였습니다. FedAvg가 500라운드 걸려 도달한 정확도에 FedACG는 **156라운드**에 도달했습니다. 라운드당 통신량이 같으므로 같은 정확도까지 통신을 약 **3.2배** 적게 썼습니다.

![설정 A 학습 곡선](results/figures/main_curve.png)

**2) 참여 규모별 통신 시간 (논문).** FedACG에서 최근 평가 3회 평균이 42%에 처음 도달한 라운드는 5개 참여 **156**, 10개 참여 **121**로 10개가 35라운드 빨랐습니다. 그러나 노트북 한 대의 Wi-Fi 링크를 공유한 실측에서 10개 참여의 라운드당 송수신 시간은 5개의 **1.95배·2.03배**였고, 둘을 곱한 추정 누적 통신 시간은 **5개 참여가 33.8%·36.5% 짧았습니다.** 단, 단말의 로컬 학습이 병렬로 진행된다고 보면 라운드당 로컬 학습 시간이 약 **45~48초**를 넘을 때 10개 참여가 더 빨라집니다 (Colab T4에서는 클라이언트당 약 3.5초).

![Wi-Fi 송수신 시간](results/paper/wifi_transfer_times.png)

> **목표 정확도 정의의 차이.** 위 1)의 "156라운드"와 표의 라운드 절감은 *FedAvg의 최종 정확도(42.19%)* 를 목표로 잡은 값입니다(`analysis/analyze_results.py`). 논문은 *공통 목표 42%* 와 *최근 평가 3회 평균* 기준을 쓰므로 FedAvg 도달 라운드가 486으로 나옵니다(`analysis/paper_comm_time.py`). 두 값 모두 같은 CSV에서 계산됩니다.

## 수행 내역

### 1. 공식 코드 구동 중 직접 고친 점
원본 코드는 Python 3.7 · PyTorch 1.11과 대용량 RAM을 전제로 합니다. 무료 Colab(T4 GPU, RAM 12.7GB, 세션 끊김)에서 돌리기 위해 세 곳을 고쳤습니다. 모든 변경은 `[colab-kit]` 주석으로 표시했고, 전체 diff는 [colab/fedacg_colab.patch](colab/fedacg_colab.patch)에 있습니다.

| 수정 | 파일 | 내용 | 검증 |
|---|---|---|---|
| 메모리 절약 | `trainers/base_trainer.py` | 클라이언트 100개가 ResNet-18을 2벌씩 들고 있으면 RAM 약 9GB가 필요하다. 순차 학습에서는 매 라운드 전역 가중치를 다시 불러오므로 모델 한 벌을 공유하게 했다 (`+share_client_model=True`). 공유 모델에서 돌려받은 가중치는 복제해 덮어쓰기를 막았다. | 원래 방식과 최종 가중치 차이 0 |
| 이어 돌리기 | `trainers/base_trainer.py` | 원본의 재개 기능은 모델만 저장해서 FedACG의 서버 모멘텀이 사라진다. 모델, 서버 모멘텀, 난수 상태(numpy·python·torch·CUDA)를 N라운드마다 원자적으로 저장하고, 재개 시 이후 CSV 행을 정리한다 (`+resume_ckpt`, `+ckpt_freq`). | 끊었다 이은 결과 = 한 번에 돌린 결과 |
| 기록·호환 | `trainers/base_trainer.py`, `federated_train.py`, `utils/data.py` | 라운드별 정확도·손실·학습률·시간을 CSV로 저장 (`+results_csv`), 최신 wandb 호환, 라벨만 필요할 때 이미지 변환을 건너뛰어 속도 개선 | 8개 실험 모두 완료 |

실제로 Colab 세션이 끊긴 FedAvg 실험 2개(`iid_p5`, `dir0.3_p10`)와 FedACG 실험 1개(`dir0.3_p10`)를 저장 지점에서 이어서 끝냈습니다. 로그는 [results/logs](results/logs)에 있습니다.

### 3. 확장: Wi-Fi 실측과 참여 규모별 누적 통신 시간 (논문)
기존 연구는 통신 효율을 목표 정확도까지의 **라운드 수**로 비교합니다. 참여 클라이언트가 늘면 라운드 수는 줄지만, 모델을 클라이언트마다 따로 주고받으면 라운드당 전송량이 늘고 같은 Wi-Fi 링크를 공유하면 라운드당 시간도 길어집니다. 이를 반영하기 위해 다음을 추가했습니다.

| 추가 | 내용 |
|---|---|
| 목표 도달 라운드 산정 | 평가 시점 변동을 줄이려고 최근 평가 3회 평균이 공통 목표(40·42·45%)에 처음 도달한 라운드 R_k(q)를 구함 |
| Wi-Fi 실측 | PC에 HTTP/1.1 서버, 노트북에 가상 클라이언트 k개(스레드). 동기화 후 클라이언트당 45,000,000 B(ResNet-18 크기)를 내려받고 같은 크기를 올림. 노트북 단조 시계로 전체 완료 시간 측정. 2세트 × 조건별 3회 ([wifi/](wifi)) |
| 누적 통신 시간 추정 | T̂ = R_k(q) × (세트별 라운드당 시간 중앙값), 전환 기준 R_5/R_10과 시간 비율 비교 |
| 로컬 학습 손익분기 | 로컬 학습 시간 τ를 더했을 때 두 조건이 같아지는 τ와, T4 로그의 실제 로컬 학습 시간 비교 |

| 결과 (FedACG, 목표 42%) | 5개 참여 | 10개 참여 |
|---|---|---|
| 목표 도달 라운드 | 156 | 121 |
| 라운드당 송수신 시간 중앙값 (세트 A / B) | 19.79 s / 18.94 s | 38.52 s / 38.43 s |
| 추정 누적 통신 시간 (세트 A / B) | 51.4분 / 49.2분 | 77.7분 / 77.5분 |

전체 수치는 [results/paper/paper_numbers.md](results/paper/paper_numbers.md)에 있습니다.

### 2. 비교 실험
| 항목 | 값 |
|---|---|
| 데이터 · 모델 | CIFAR-100 · ResNet-18 |
| 클라이언트 | 100대 |
| 로컬 학습 | 5 epoch · batch 50 · lr 0.1 · weight decay 0.001 |
| 라운드 | 500 (원 논문 1000) · 5라운드마다 평가 |
| 하이퍼파라미터 | 공식 README 명령어 그대로 (FedACG: λ=0.85, β=0.001, lr decay 0.995 / FedAvg: lr decay 0.998) |
| 환경 | Google Colab T4 · seed 0 · 설정당 1회 실행 |
| 실행 시간 | 실험당 약 2.3~2.7시간 (참여율 5%), 약 4.8~5.2시간 (10%) |

| 설정 | 데이터 분포 | 참여율 |
|---|---|---|
| A (원 논문) | Dirichlet α=0.3 | 5% |
| B | Dirichlet α=0.6 | 5% |
| C | IID | 5% |
| D | Dirichlet α=0.3 | 10% |

## 결과

### 원 논문 재현 (500라운드 정확도, %)
| 설정 | FedAvg 원 논문 | FedAvg 재현 | FedACG 원 논문 | FedACG 재현 |
|---|---|---|---|---|
| A · α=0.3 · 5% | 41.88 | 42.22 | 55.79 | 57.78 |
| B · α=0.6 · 5% | 43.91 | 42.51 | 58.82 | 57.84 |
| C · IID · 5% | 43.60 | 44.83 | 58.23 | 58.15 |

원 논문 수치: CVPR 2024 Table 1(a) (설정 A), arXiv v2 Table 8·9 (설정 B·C, 해당 버전에서는 방법 이름이 FedAGM). 재현 값은 500라운드 시점 1회 측정입니다.

### FedAvg 대비 (최종 정확도 = 마지막 평가 3회 평균)
| 설정 | FedAvg | FedACG | 차이 (%p) | FedAvg 최종 정확도에 도달한 라운드 (FedAvg → FedACG) | 라운드 절감 |
|---|---|---|---|---|---|
| A · α=0.3 · 5% | 42.2 | 58.2 | +16.0 | 500 → 156 | 3.2× |
| B · α=0.6 · 5% | 42.7 | 57.3 | +14.6 | 491 → 171 | 2.9× |
| C · IID · 5% | 44.9 | 57.9 | +13.0 | 491 → 176 | 2.8× |
| D · α=0.3 · 10% | 44.8 | 58.0 | +13.2 | 496 → 146 | 3.4× |

![4개 설정 학습 곡선](results/figures/accuracy_curves.png)

**해석**
- 데이터 이질성이 클수록 격차가 컸다: IID +13.0 → α=0.6 +14.6 → α=0.3 +16.0 %p
- 참여율이 낮을수록 격차가 컸다: 10% +13.2 → 5% +16.0 %p (논문 주장과 같은 방향)
- FedACG는 설정에 덜 흔들렸다: 최종 정확도 범위 FedACG 57.3~58.2%, FedAvg 42.2~44.9%

### 한계
- 설정당 1회 실행이라 1%p 안팎의 차이는 우연일 수 있다.
- 500라운드로 원 논문의 절반이다.
- 공식 명령어를 따르다 보니 학습률 감쇠율이 방법마다 다르다 (FedACG 0.995, FedAvg 0.998). 정확도 차이에 이 영향이 일부 섞였을 수 있다.
- 설정 A에서 FedACG가 원 논문보다 약 2%p 높게 나온 원인은 확인하지 못했다 (라이브러리 버전, GPU, cuDNN benchmark 설정 차이 가능).
- Wi-Fi 실측은 노트북 한 대에서 가상 클라이언트가 링크를 공유한 조건이다. 여러 물리 단말의 무선 경합, 단말별 자원 차이, 학습 중 통신 변화는 반영하지 않았다.
- 추정 누적 통신 시간에는 로컬 학습, 모델 역직렬화, 서버 집계 시간이 빠져 있다.

## 실행 방법

### Google Colab (권장)
1. [colab/FedACG_vs_FedAvg_Colab.ipynb](colab/FedACG_vs_FedAvg_Colab.ipynb)를 Colab에서 연다.
2. 런타임 → 런타임 유형 변경 → **T4 GPU**
3. ① 설정 셀에서 `RUN_ID`(1~8)를 고르고 **모두 실행**. 결과는 Google Drive `FedACG_results/`에 저장된다.
4. 세션이 끊기면 다시 **모두 실행** → 마지막 체크포인트부터 이어서 돌아간다.
5. 맨 아래 **B. 결과 분석** 셀이 그래프와 표를 만든다.

노트북은 원본 저장소를 받아 [colab/fedacg_colab.patch](colab/fedacg_colab.patch)를 적용하므로, 이 저장소 없이도 노트북 파일 하나로 실행된다.

### 직접 실행 (GPU 서버)
```bash
pip install torch torchvision hydra-core==1.3.2 hydra-colorlog coloredlogs omegaconf torchinfo torchmetrics tabulate wandb

# 설정 A · FedACG
python federated_train.py server=FedACG client=ACG exp_name=FedACG dataset=cifar100 \
  trainer.num_clients=100 split.alpha=0.3 trainer.participation_rate=0.05 batch_size=50 \
  trainer.local_lr_decay=0.995 trainer.global_rounds=500 eval.freq=5 wandb=False \
  +share_client_model=True +results_csv=results/FedACG__dir0.3_p5.csv \
  +resume_ckpt=ckpt/FedACG__dir0.3_p5.pt +ckpt_freq=10

# 설정 A · FedAvg
python federated_train.py server=base client=base exp_name=FedAvg dataset=cifar100 \
  trainer.num_clients=100 split.alpha=0.3 trainer.participation_rate=0.05 batch_size=50 \
  trainer.global_rounds=500 eval.freq=5 wandb=False \
  +share_client_model=True +results_csv=results/FedAvg__dir0.3_p5.csv \
  +resume_ckpt=ckpt/FedAvg__dir0.3_p5.pt +ckpt_freq=10

# 결과 분석
python analysis/analyze_results.py results
```
설정 B·C·D는 `split.alpha=0.6`, `split.mode=iid`, `trainer.participation_rate=0.1`로 바꾼다.

### Wi-Fi 실측과 논문 수치 재현
**측정 환경**: PC(서버, 게이트웨이 역할)와 노트북(가상 클라이언트)을 같은 Wi-Fi에 연결. 클라이언트당 방향별 페이로드 45,000,000 B(0으로 채운 바이트열), 조건(5개·10개)을 한 쌍으로 세트당 3회, 실행 순서 5·10 → 10·5 → 5·10.

**측정 방법** (Python 3.8 이상, 표준 라이브러리만 사용)
```bash
# 1) PC: 서버 실행 (방화벽에서 8000번 포트 허용)
python wifi/server.py --host 0.0.0.0 --port 8000 --payload 45000000

# 2) 노트북: PC의 IP로 측정 (5·10 → 10·5 → 5·10, 결과 CSV 저장)
python wifi/client.py --server <PC_IP>:8000 --payload 45000000 --out wifi/wifi_run_04.csv
```
- `server.py`: `GET /model`로 클라이언트당 페이로드를 내려보내고, `POST /update`로 같은 크기의 본문을 끝까지 받은 뒤 응답한다.
- `client.py`: 가상 클라이언트 k개를 스레드로 만들어 각자 HTTP/1.1 연결을 연 뒤, 장벽에서 동기화해 동시에 다운로드 → 업로드를 수행한다. 작업 제출 직전부터 모든 클라이언트의 업로드 완료 응답까지를 단조 시계로 잰다.
- 논문의 세트 A·B는 위 절차로 측정한 결과이다. 새로 측정한 CSV를 `wifi/`에 `wifi_run_*.csv` 이름으로 두면 `paper_comm_time.py`가 세트 C, D…로 함께 계산한다.

**측정 결과 형식** ([wifi/wifi_run_02.csv](wifi/wifi_run_02.csv) = 세트 A, [wifi/wifi_run_03.csv](wifi/wifi_run_03.csv) = 세트 B)

| 열 | 의미 |
|---|---|
| `trial` | 반복 번호 |
| `clients` | 가상 클라이언트 수 k |
| `seconds` | 작업 제출 직전부터 모든 클라이언트의 업로드 완료 응답까지 걸린 시간 |
| `download_bytes`, `upload_bytes` | 라운드 전체 응용 계층 페이로드 (HTTP 본문 기준) |
| `payload_bytes_per_direction_per_client` | 클라이언트당 방향별 페이로드 |

**논문 수치 재현** (학습 CSV·로그와 Wi-Fi CSV만 있으면 GPU 없이 실행)
```bash
pip install pandas matplotlib
python analysis/paper_comm_time.py results wifi
# → results/paper/paper_numbers.md, results/paper/wifi_transfer_times.png
```

## 폴더 구조
```
├── README.md                  이 문서
├── README_original.md         원본 저장소 README
├── federated_train.py         [수정] wandb 호환
├── trainers/base_trainer.py   [수정] 메모리 절약 · 이어 돌리기 · CSV 기록
├── utils/data.py              [수정] 라벨 읽기 속도 개선
├── colab/                     Colab 노트북 · 수정 patch
├── analysis/
│   ├── analyze_results.py     FedAvg vs FedACG 비교 그래프 · 요약 표
│   └── paper_comm_time.py     [추가] 논문 수치 재현 (목표 도달 라운드 · 누적 통신 시간 · τ 손익분기)
├── wifi/                      [추가] Wi-Fi 측정 서버·클라이언트 스크립트, 실측 결과 (세트 A·B)
└── results/                   8개 실험 CSV · 로그 · 그래프 · 요약 표
    └── paper/                 [추가] 논문 수치 · Wi-Fi 그림
```

## 참고문헌
- G. Kim, J. Kim, B. Han. Communication-Efficient Federated Learning with Accelerated Client Gradient. CVPR 2024.
- J. Chen, H. Yan, Z. Liu, M. Zhang, H. Xiong, S. Yu. When Federated Learning Meets Privacy-Preserving Computation. ACM Computing Surveys 56(12), 2024.
- B. McMahan et al. Communication-Efficient Learning of Deep Networks from Decentralized Data. AISTATS 2017.
- T. Nishio, R. Yonetani. Client Selection for Federated Learning with Heterogeneous Resources in Mobile Edge. IEEE ICC 2019.
- R. J. Hayek et al. Beyond Assumptions: Measuring Federated Learning over Real 5G Networks. arXiv:2504.04678, 2026.
