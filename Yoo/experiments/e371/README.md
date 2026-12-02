# 회복 PI를 시험할지와 90분 후에 계속할지를 순차적으로 결정

첫 결정은 FCSRL·Park의 유량과 회복 직전 센서를 사용한다. 실제로 PI를 켠 경로에서만 90분 뒤 NH4·최대 DO와 공급 반응을 읽고 지속 또는 해제를 결정한다. 적합 주 하나를 제외한 자료로 두 규칙을 함께 고르며, 확인 기간은 적합 전체에서 고른 정책으로 평가한다. [설계 및 정보 사용 시각](REFERENCES_AND_DESIGN.md), [순차 선택과 물리 제약 검산](sequential.py)

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /home/jio/fcsrl_src/.venv-skl191/bin/python Yoo/experiments/e371/sequential.py /home/jio/fcsrl_src/results
```

## 주를 분리한 결과

당일에는 20조건 중 11개에서 수질과 양의 절감을 지켰고 0.5% 절감까지 지킨 조건은 6개였다. 30시간에는 각각 9개와 6개였다. 두 모형과 당일·익일을 함께 요구하면 0.5% 기준은 적합 0/5, 확인 1/5(시드 14), 공동 0/5였다. 반면 두 기간 전체 결과를 보고 한 쌍의 규칙을 고르면 시드 10·13·14에서 목표에 닿았다. [판정](by_seed.csv), [조건별 수치](metrics.csv), [사후 최적값](hindsight.csv)

각 시드의 적합·확인에서 선택한 규칙을 모의 공정에 직접 넣어 두 모형 총 1,200개 경로를 다시 실행했다. 미시작 경로의 후반 관측은 결측으로 유지했고, 시작 경로에서만 90분 반응을 읽었다. 저장한 결정과 120전이의 실제 공급·NH4·최대 DO가 선택한 분기 원자료와 일치했다. 재현은 학습 명령 뒤 `bash Yoo/experiments/e371/run.sh /home/jio/fcsrl_src/results`로 실행한다. [실행 검산](replay.py), [원자료 해시](trajectories.sha256), [규칙](rules.csv)
