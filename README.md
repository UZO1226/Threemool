# Threemool | 같은 공기량에서 하수처리 폭기 제어 비교

사물인터넷 Project 2, 7팀 삼무놀이(유지오, 이하경, 박성현). 하수처리장의 폭기 제어기가 같은 양의 공기로 암모늄 초과를 줄였다면, 그 개선은 유량을 제안한 학습 정책과 실행 직전에 명령을 조정한 예측 차단 중 어디에서 오는가? 팀은 먼저 공개 강화학습 구현을 구동하고, 네덜란드 Tilburg 처리장 기록으로 만든 모의 공정에서 학습 정책과 암모늄 피드백 제어기(ABAC)를 비교했다.

**선정 논문**은 Zhepeng Cen, Yihang Yao, Zuxin Liu, Ding Zhao의 *Feasibility Consistent Representation Learning for Safe Reinforcement Learning* (ICML 2024)이다. 제약 위반 가능성을 예측하는 표현을 학습해 정책에 사용한다. 팀은 저자 구현의 커밋 `d882b91`을 기준으로 재현했다. [선정 논문 원문](https://proceedings.mlr.press/v235/cen24b.html), [저자 원본 저장소와 재현 커밋](https://github.com/czp16/FCSRL/tree/d882b91054d52c7a63a18a21f7db67bbbed82b63)

[실행 안내](Docs/REPRODUCE.md) | [팀 보고서 공개 초안(PDF)](https://github.com/UZO1226/Threemool/blob/3f8e22b3040fa9ef73cc333a19a4ae16df143575/Paper/drafts/paper.pdf) | [팀 평가 조건](Compare/PROTOCOL.md)

## 직접 구동하고 수정한 부분

| 단계 | 수행 내역 | 코드와 결과 |
| --- | --- | --- |
| 원본 구동 | 유지오가 Safety Gymnasium 6개 과제에서 저자의 FCSRL + TD3-Lag를 시드 5개씩 30회 실행했다. PointGoal1의 마지막 5 epoch 평균 보상은 23.8(논문 24.4), PointGoal2는 10.3(논문 13.5)이었다. 저장된 정책을 서로 다른 맵 50개에서도 다시 평가했다. | [실행기](Yoo/experiments/e01/run_repro.py), [과제별 결과와 차이 분석](Yoo/experiments/e01/README.md) |
| 공정과 정책 연결 | 이하경이 DARROW의 센서와 유입 시계열을 15분 격자로 맞추고 상태 전이 모델과 폭기 제어 환경을 구현했다. 유지오는 11개 관측에서 총 공기 유량 하나를 정하는 PPO-Lag와 FCSRL을 같은 조건에서 학습하고, DO 센서 1~3의 단조 제약을 실제 공기 채널 3~5에 맞게 수정해 다시 평가했다. | [전처리와 공정 코드](Lee/code/darrow/README.md), [정책 학습](Yoo/experiments/e30/README.md), [매핑 수정 전후](Yoo/experiments/e35/README.md) |
| 실행 전 차단 | 박성현이 다음 암모늄 농도와 회복 가능성, DO 상한을 예측해 제안 유량을 바꾸는 차단을 구현했다. 같은 ABAC에서 차단만 켜고 끈 뒤 공급량이 겹치는 운전점을 비교했다. | [차단 구현](Park/code/min_brake.py), [41일 비교와 구간 추정](Park/experiments/e108/results.md) |
| 개선 효과 검증 | 이하경은 위험 점수로 정책 출력을 보정하고 새 시드에서도 검증했다. 개발 자료에서 개선된 후보는 새 시드에서 비용과 암모늄의 공동 기준을 충족하지 못했다. 유지오는 평가 모델과 차단 모델을 교차해 모델 선택에 따라 효과가 달라지는지도 확인했다. | [보정 결과](Lee/experiments/e71/results.md), [새 시드 결과](Lee/experiments/e71/fresh_results.md), [모델 교차 비교](Yoo/experiments/e156/results.md) |
| 하루 공기 예산 | 유지오는 모의 운전당 공급 부피를 80,000 m³로 고정하고 FCSRL에 남은 공기량과 시간을 입력했다. 같은 신경망에서 두 입력만 가린 정책, 같은 차단을 쓴 ABAC와 각각 비교했다. | [두 겨울 모델의 짝 비교 원수치](Docs/e1378-winter-budget.csv), [차이와 구간 읽는 법](Docs/REPRODUCE.md#4-예산-관측-결과-검산) |

**무엇이 개선됐나?** 기준 공정의 겨울 보류 41일에서 ABAC에 차단을 켰을 때, 같은 평균 공기량으로 보간한 네 운전점의 암모늄 초과율은 평균 0.34%p 낮았다(날짜 블록 95% 구간 0.17~0.53%p 감소). 같은 실험에서 차단을 적용한 FCSRL 앙상블과 차단 없는 PPO-Lag는 공기량 범위가 겹치지 않아 동일 공기량에서의 우위는 판단할 수 없었다. 이 비교에서 측정한 값은 모의 수질과 공급 공기 부피이며, 현장 송풍기 전력과 방류수 개선은 별도 검증 대상이다. [운전점과 판정 근거](Park/experiments/e108/results.md)

고정 차단과 일별 동일 부피 조건에서, 예산을 관측한 정책은 입력을 가린 정책보다 암모늄과 DO 상한 초과율의 합이 두 겨울 모델에서 각각 3.553%p, 3.496%p 낮았다. 같은 차단을 쓴 ABAC와 비교하면 두 모델 모두 95% 구간에 0이 포함돼 학습 정책의 추가 이득은 확인되지 않았다. [비교 조건과 수치](Docs/REPRODUCE.md#4-예산-관측-결과-검산)

## 실행 방법

처음 보는 사람은 1번으로 저장소의 수치를 확인한 뒤, 목적에 따라 2번이나 3번을 진행할 수 있다.

1. **저장된 결과 검산.** 아래 명령은 Python 3 표준 라이브러리로 겨울 개발 40일의 하루 평균 비용을 확인한다. 비용은 하루 95스텝에서 암모늄 초과와 DO 상한 초과를 각각 세어 더한 값이다. 위의 41일 결과는 초과율을 보고한다.
2. **원본 논문 재현.** Linux, Python 3.10, MuJoCo, Safety Gymnasium, CUDA GPU를 사용한다. PointGoal1 한 시드 또는 6과제 전체를 실행해 보상과 비용을 얻는다. [환경 설치와 원본 실행 명령](Docs/REPRODUCE.md#2-원본-논문-구동)
3. **하수처리 공정 재현.** Kaggle DARROW의 온라인 관측 및 유입 CSV 두 개를 준비한다. 대리 모델 생성, FCSRL 한 시드 학습, 같은 날짜의 ABAC 차단 켬/끔 비교까지 실행한다. [데이터 준비와 공정 실행 명령](Docs/REPRODUCE.md#3-darrow-공정-구동)

```bash
git clone https://github.com/UZO1226/Threemool.git
cd Threemool
python3 - <<'PY'
import json
from pathlib import Path

means = json.loads(Path("Yoo/experiments/e156/summary.json").read_text())["means"]
off = means["v11_abac_none"]["cost"]
on = means["v11_abac_shield-v11"]["cost"]
print(f"차단 끔 {off:.3f}, 켬 {on:.3f}, 하루 비용 차이 {on - off:+.3f}")
PY
```

예상 출력은 `차단 끔 5.195, 켬 4.625, 하루 비용 차이 -0.570`이다. 같은 순서의 하루 평균 공기량은 80,673 m³와 80,602 m³였다. [날짜별 비교와 신뢰구간](Park/experiments/e86/results.md)

## 저장소 안내

[유지오 실험](Yoo/README.md) | [이하경 실험](Lee/RESULT.md) | [박성현 실험](Park/README.md) | [논문](Paper/) | [발표 자료](Slides/) | [수행계획서](Docs/) | [협업 규칙](RULES/BRANCH_RULES.md)
