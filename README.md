# FedACG 재현과 FedAvg 비교 실험

**사물인터넷 Project 2** · 한밭대학교 · 오전반 7조 *피도 안 마른* (이풍은 · 유정현 · 이시연)

이 저장소는 CVPR 2024 논문 **FedACG**의 공식 코드([geehokim/FedACG](https://github.com/geehokim/FedACG), commit `62b6e95`)를 fork해서, 무료 Google Colab에서 돌아가도록 고치고 FedAvg와 4가지 설정에서 비교한 기록입니다. 원본 README는 [README_original.md](README_original.md)에 그대로 남겨 두었습니다.

| 구분 | 논문 |
|---|---|
| 구현체 논문 | Kim, Kim, Han. *Communication-Efficient Federated Learning with Accelerated Client Gradient.* CVPR 2024. [arXiv:2201.03172](https://arxiv.org/abs/2201.03172) |
| 서베이 논문 | Chen et al. *When Federated Learning Meets Privacy-Preserving Computation.* ACM Computing Surveys 56(12), 2024. [doi:10.1145/3679013](https://doi.org/10.1145/3679013) |

## 핵심 결과

원 논문 설정(CIFAR-100, Dirichlet α=0.3, 참여율 5%)에서 FedACG의 최종 정확도는 **58.2%**, FedAvg는 **42.2%**였습니다. FedAvg가 500라운드 걸려 도달한 정확도에 FedACG는 **156라운드**에 도달했습니다. 라운드당 통신량이 같으므로 같은 정확도까지 통신을 약 **3.2배** 적게 썼습니다.

![설정 A 학습 곡선](results/figures/main_curve.png)

## 수행 내역

### 1. 공식 코드 구동 중 직접 고친 점
원본 코드는 Python 3.7 · PyTorch 1.11과 대용량 RAM을 전제로 합니다. 무료 Colab(T4 GPU, RAM 12.7GB, 세션 끊김)에서 돌리기 위해 세 곳을 고쳤습니다. 모든 변경은 `[colab-kit]` 주석으로 표시했고, 전체 diff는 [colab/fedacg_colab.patch](colab/fedacg_colab.patch)에 있습니다.

| 수정 | 파일 | 내용 | 검증 |
|---|---|---|---|
| 메모리 절약 | `trainers/base_trainer.py` | 클라이언트 100개가 ResNet-18을 2벌씩 들고 있으면 RAM 약 9GB가 필요하다. 순차 학습에서는 매 라운드 전역 가중치를 다시 불러오므로 모델 한 벌을 공유하게 했다 (`+share_client_model=True`). 공유 모델에서 돌려받은 가중치는 복제해 덮어쓰기를 막았다. | 원래 방식과 최종 가중치 차이 0 |
| 이어 돌리기 | `trainers/base_trainer.py` | 원본의 재개 기능은 모델만 저장해서 FedACG의 서버 모멘텀이 사라진다. 모델, 서버 모멘텀, 난수 상태(numpy·python·torch·CUDA)를 N라운드마다 원자적으로 저장하고, 재개 시 이후 CSV 행을 정리한다 (`+resume_ckpt`, `+ckpt_freq`). | 끊었다 이은 결과 = 한 번에 돌린 결과 |
| 기록·호환 | `trainers/base_trainer.py`, `federated_train.py`, `utils/data.py` | 라운드별 정확도·손실·학습률·시간을 CSV로 저장 (`+results_csv`), 최신 wandb 호환, 라벨만 필요할 때 이미지 변환을 건너뛰어 속도 개선 | 8개 실험 모두 완료 |

실제로 Colab 세션이 끊긴 FedAvg 실험 2개(`iid_p5`, `dir0.3_p10`)와 FedACG 실험 1개(`dir0.3_p10`)를 저장 지점에서 이어서 끝냈습니다. 로그는 [results/logs](results/logs)에 있습니다.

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

## 폴더 구조
```
├── README.md                  이 문서
├── README_original.md         원본 저장소 README
├── federated_train.py         [수정] wandb 호환
├── trainers/base_trainer.py   [수정] 메모리 절약 · 이어 돌리기 · CSV 기록
├── utils/data.py              [수정] 라벨 읽기 속도 개선
├── colab/                     Colab 노트북 · 수정 patch
├── analysis/                  결과 분석 · 그래프 스크립트
└── results/                   8개 실험 CSV · 로그 · 그래프 · 요약 표
```

## 참고문헌
- G. Kim, J. Kim, B. Han. Communication-Efficient Federated Learning with Accelerated Client Gradient. CVPR 2024.
- J. Chen, H. Yan, Z. Liu, M. Zhang, H. Xiong, S. Yu. When Federated Learning Meets Privacy-Preserving Computation. ACM Computing Surveys 56(12), 2024.
- B. McMahan et al. Communication-Efficient Learning of Deep Networks from Decentralized Data. AISTATS 2017.
