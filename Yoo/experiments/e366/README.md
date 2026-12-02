# 회복 직전 두 제어기의 유량까지 관측하는 규칙

센서 다섯 값에 Park 통과 기본 유량, NH4 목표와의 차이 및 실제 허용되는 공급 변화량을 더했다. 주별로 고른 공통 문턱과 확인 기간에 고정한 문턱으로 회복 제어를 한 번 켜거나 끈다. 분기 궤적에서 계산한 결과를 새 폐루프 운전과 대조한다. [설계](REFERENCES_AND_DESIGN.md), [문턱 적합과 공동 기간 사후 계산](authority_rule.py), [운전 시점 센서 결정 및 새 경로 재생](online.py)

```bash
OPENBLAS_NUM_THREADS=1 /home/jio/fcsrl_src/.venv-skl191/bin/python Yoo/experiments/e366/authority_rule.py /home/jio/fcsrl_src/results
bash Yoo/experiments/e366/run.sh /home/jio/fcsrl_src/results
```

## 저장된 두 분기에서 확인한 결과

다섯 센서 입력에 세 유량 입력을 추가하자 훈련 최소 절감률이 오른 적합은 총 65회 중 12회였다. 30시간 수질 및 양의 절감은 10/20에서 11/20, 0.5% 절감 및 수질은 두 방법 모두 6/20이었다. 적합 주를 제외한 평가와 확인 기간에 공동 통과한 시드는 0/5였다. 두 기간 결과를 모두 보고 한 시드에 공통 문턱 하나를 고른 진단에서도 양 방법 모두 시드 14만 0.5%를 넘었다. 그 시드의 수질 제약하 최소 절감률은 1.899%였다. 현재 수치의 합산 근거는 실제 후보 운전의 원시 궤적이다. [조건별 지표](metrics.csv), [훈련 규칙](rules.csv), [두 기간 공통 문턱의 최대치](hindsight.csv), [시드별 통과](by_seed.csv)

폐루프 재생 20조건이 모두 끝났다. 1,200개 경로에서 운전 중 한 결정과 분기 선택이 일치했고, 120전이의 실제 공급·NH4·최대 DO가 저장된 해당 경로와 정확히 일치했다. 활성일의 결정 직전 여덟 입력도 다시 계산했다. [재생 파일 20개 체크섬](trajectories.sha256)
