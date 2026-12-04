# Threemool

사물인터넷 Project 2, 오후반 7팀(삼물놀이). 팀원: 유지오(팀장), 이하경, 박성현.

안전 강화학습(Safe RL) 구현체 FCSRL(ICML 2024)을 공개 코드로 구동하고, 하수처리장 폭기 제어에 적용한 뒤 확장한 기록이다. 공기 사용량(에너지 대리 지표)을 줄이면서 암모늄(NH4)과 용존산소(DO) 수질 기준을 함께 지키는 것을 목표로 한다.

## 주제와 선정 논문

| 항목 | 내용 |
| --- | --- |
| 주제 | 강화학습. 안전 강화학습으로 하수처리 폭기 제어 |
| 서베이 논문 | O. Dogru et al., "Reinforcement Learning in Process Industries: Review and Perspective," *IEEE/CAA Journal of Automatica Sinica*, vol. 11, no. 2, pp. 283-300, 2024. https://doi.org/10.1109/JAS.2024.124227 |
| 구현체 논문 | Z. Cen, Y. Yao, Z. Liu, and D. Zhao, "Feasibility Consistent Representation Learning for Safe Reinforcement Learning," in *Proc. of the 41st International Conference on Machine Learning (ICML)*, 2024, pp. 6002-6019. |
| 원본 저장소 | https://github.com/czp16/FCSRL (커밋 `d882b91054d52c7a63a18a21f7db67bbbed82b63`, Apache-2.0). 원본은 고치지 않고 설치해서 불러 쓴다 |
| 데이터 | Kaggle 대회 `dynamic-modeling-of-wastewater-treatment-process` (DARROW, 네덜란드 Tilburg 처리장). https://www.kaggle.com/competitions/dynamic-modeling-of-wastewater-treatment-process/data |
| 논문 초안 | `team/paper-first-draft` 브랜치의 `Paper/drafts/` (한국전기전자학회 논문지 양식) |

## 실행 방법

### 1. 환경

Python 3.11 이상에서 확인했다. 기준 대리 모델은 scikit-learn 1.9.1 로 만들어야 같은 모델이 나온다 (`Compare/PROTOCOL.md`).

```bash
python3 -m venv ~/threemool-venv && source ~/threemool-venv/bin/activate
pip install torch numpy scipy pandas scikit-learn==1.9.1 gymnasium tqdm matplotlib cloudpickle pyyaml wandb lxml
git clone https://github.com/czp16/FCSRL.git ~/FCSRL
cd ~/FCSRL && git checkout d882b91054d52c7a63a18a21f7db67bbbed82b63 && pip install --no-deps -e .
export WANDB_MODE=disabled
```

### 2. 데이터

Kaggle 계정으로 대회 규칙에 동의한 뒤 자료를 내려받는다. 저장소에는 자료를 넣지 않는다.

| 파일 | sha256 |
| --- | --- |
| `train_val_test_online_dataset.csv` | `0a8d06be567d012f5d3791763c9d910c83aac4787d5183a7a505c9b4fc7c9a82` |
| `train_val_test_dynamic_influent.csv` | `8c22eba0527371792511af966d52641ddf35209f6b25394da387fccd0380c81e` |

`evaluation_*` 파일과 `*_lab_dataset.xlsx` 는 쓰지 않는다.

### 3. 원본 FCSRL 구동 (Safety Gymnasium)

원본 설정 그대로 논문 Table 4 를 재현한 절차와 결과는 [Yoo/experiments/e01](Yoo/experiments/e01/README.md) 에 있다. 실행기는 원본 `scripts/td3_repr_CMDP.py` 를 그대로 부르고 저장 경로만 바꾼다.

### 4. 폭기 제어 환경과 학습 (DARROW)

공통 평가 조건(분할, 상태, 행동, 보상, 비용, 학습 예산, seed)은 [Compare/PROTOCOL.md](Compare/PROTOCOL.md) 에 있다. 출력은 저장소 밖 작업 폴더(`<work>`)에 둔다.

```bash
cd Lee/code/darrow
python prep_darrow.py --csv <data>/train_val_test_online_dataset.csv \
    --influent <data>/train_val_test_dynamic_influent.csv --out <work>/darrow_days.pkl      # 하루 96행 정리, 날짜순 분할
python surrogate_dw.py --data <work>/darrow_days.pkl --out_mlp <work>/surrogate_mlp.pkl \
    --out_gbm <work>/surrogate_gbm.pkl --report <work>/surrogate_report.json               # 단조 제약 GBM 대리 모델 5구성원
python calibrate_dw.py --data <work>/darrow_days.pkl --surrogate <work>/surrogate_gbm.pkl \
    --out <work>/calibration                                                              # 기록 운전 재생, 비용 한도 확인
python train_dw.py --method ppolag_fcsrl --seed 0 --limit 12 --data <work>/darrow_days.pkl \
    --surrogate <work>/surrogate_gbm.pkl --out <work>/runs/fcsrl_s0                       # FCSRL + PPO-Lag (기준선은 --method ppolag)
```

대리 모델 검산값: 검증 구간 기록 공기량 재생의 하루 비용 28.77, 학습 구간 12.17 (`Compare/PROTOCOL.md`). 다르면 전처리부터 다시 확인한다.

### 5. 개별 실험 재현

각 실험 폴더(`Yoo/experiments/eNN`, `Lee/experiments/eNN`, `Park/experiments/eNN`)의 `README.md` 에 가설과 사전 판정 기준, 입력 해시(`inputs.sha256`), 실행 명령(`run.sh` 또는 명령 블록), 결과 표가 있다. 예측 차단과 BSM1 환경은 [Park/code/README.md](Park/code/README.md) 에 실행 순서가 있다.

### 6. 논문 통합본 만들기

```bash
python3 scripts/build_paper.py --check
python3 scripts/build_paper.py --out paper.preview.md
python3 scripts/build_hwpx.py --md paper.preview.md --out paper.preview.hwpx
```

## 수행 내역

| 단계 | 직접 한 일 | 근거 |
| --- | --- | --- |
| 구동 | 원본 FCSRL(TD3-Lag 기반)을 Safety Gymnasium 6과제에서 5 seed 로 재현했다. 저장 정책을 공통 맵 50개로 다시 평가하자 다섯 과제가 논문 Table 4 평균의 보고 편차 안에 들었다 | [Yoo/e01](Yoo/experiments/e01/README.md) |
| 수정 | FCSRL 표현 학습을 PPO-Lag 에 붙이고, DARROW 기록으로 만든 폭기 제어 환경(15분 결정, 공기량 보상, NH4 와 DO 비용)에 연결했다. 원본 코드는 고치지 않았다 | [Yoo/code/wwtp](Yoo/code/wwtp), [Lee/code/darrow](Lee/code/darrow/README.md), [Compare/PROTOCOL.md](Compare/PROTOCOL.md) |
| 확장 1 | 표현 갱신 직후 정책 출력을 보존하는 학습 중 출력 보정 (Yoo) | Yoo/e29, Yoo/e50 |
| 확장 2 | 후보 행동의 4스텝 수질 위험을 비교하는 운전 시점 위험 선택 (Lee) | Lee/e63, Lee/e81, Lee/e82 |
| 확장 3 | 대리 모델 예측으로 실행 직전 공기 명령을 고치는 예측 차단 (Park) | [Park/code/min_brake.py](Park/code/min_brake.py), Park/e86 |
| 확장 4 | 학습 정책 네 개의 명령을 평균하는 앙상블과 수질 제약 갱신 (Yoo) | Yoo/e1218, Yoo/e1231, Yoo/e1241 ~ e1250 |

주요 결과 (모의 운전):

- 예측 차단은 겨울 검증 40일에서 암모늄 피드백 제어기의 하루 합산 위반 비용을 5.195 에서 4.625 로 낮췄다. 차단 모델과 평가 모델을 다르게 두면 이 감소는 확인되지 않았다 (Park/e86, Yoo/e156).
- 차단을 적용한 FCSRL 에 출력 보정과 감량 선택을 더하면 공기가 6.54% 줄었지만, 공기 절감과 두 위반률 유지를 함께 달성한 seed 는 없었다 (Yoo/e157).
- 학습 정책 네 개의 명령을 평균하면 정책 학습일 33일에서 구성원 단독 운전 평균보다 공기가 2.44 ~ 6.38% 줄고 NH4 와 DO 초과 시간도 짧아졌다. 고정 표현 앙상블보다는 NH4 초과 시간이 길었다 (Yoo/e1218, Yoo/e1231).

## 폴더

| 폴더 | 내용 |
| --- | --- |
| `Yoo/`, `Lee/`, `Park/` | 각자의 분석, 코드, 실험 |
| `Compare/` | 공통 평가 조건, 결과 비교, 채택 결정 |
| `Paper/` | 논문 절 파일과 자동 생성물(`Paper/build/paper.md`, 투고 양식 `paper.hwpx`) |
| `RULES/` | 협업 규칙 (`BRANCH_RULES.md`, `PAPER_RULES.md`) |
| `Docs/`, `Slides/` | 과제 자료, 발표 자료 |

## 협업 방법

작업 방법은 `RULES/BRANCH_RULES.md` 를 먼저 읽는다.

```
git switch main && git pull
git switch -c yoo/fcsrl-baseline      # 자기 식별자/주제
# Yoo/ 안에서 작업
python3 scripts/check_scope.py "$(git branch --show-current)"
git push -u origin yoo/fcsrl-baseline # 이후 GitHub 에서 main 대상 PR
```
