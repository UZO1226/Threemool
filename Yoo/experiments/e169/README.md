# e169 두 대리 모델에서 공기량을 맞춘 강건성 판정

기존 PPO-Lag와 FCSRL의 마지막 정책 10개를 고정하고 2개 공정 모델, 5개 공기 배율, 40일과 5개 구성원에서 총 20,000일을 모의 평가했다. 100개 조건이 모두 정상 종료됐다. 공기 배율 1에서 각 정책과 seed의 v1.1 재생은 기존 e155 학습 날짜의 NH4 및 DO 위반 시점과 일치했다.

| 공정 모델 | PPO 공기 (m³/일) | FCSRL 공기 | PPO 비용 | FCSRL 비용 |
| --- | ---: | ---: | ---: | ---: |
| 학습 모델 v1.1 | 66,922 | 71,052 | 10.73 | 11.72 |
| 교체 모델 prefix148 | 97,532 | 94,552 | 28.54 | 22.71 |

위 표는 원배율이다. 모형 교체로 하루 비용이 PPO는 17.81, FCSRL은 10.99 증가했다. 동시에 공기도 변했다. 0.8부터 1.25까지 배율을 적용해도 4개 곡선의 실제 일평균 공기가 겹친 seed는 0, 3 둘뿐이었다. 나머지 세 seed의 공통 구간 부족분은 7,354, 11,440, 6,761 m³/일이었다. 다섯 seed 전체에서 같은 공기를 공급한 비용 이중차는 정의되지 않는다. 날짜와 seed 재표집 중 13/2,000회(0.65%)만 교집합을 만족해 사전 기준 95%에 미달했다. metrics.csv의 조건부 분위수는 이 13회에만 해당해 전체 비용 차이의 신뢰구간으로 사용할 수 없다.

판정은 보류다. 이번 자료는 FCSRL의 강건성 우위와 열위 어느 쪽도 결정하지 못한다. 이 결과를 근거로 계획의 2단계 재학습을 시작할 수 없다. 현재 40일은 두 정책과 v1.1의 학습 기간에 포함되며, 모델 민감도 관찰이다. 겨울 및 최종 시험은 사용하지 않았다.

설계 2e2c4fa, 실행 0774bf9, 짝 재표집 seed 0. 두 모델, 정책과 구성원을 모두 고정했다. 날짜별 95개 전이에서 비용은 NH4와 DO 위반 지시값 합이며, 총 공기는 m³/h를 0.25시간으로 적분한다. [설계](REFERENCES_AND_DESIGN.md), [100개 곡선점](curves.csv), [seed별 공통 구간](overlap.csv), [집계](metrics.csv). 전체 시간 경로는 /home/jio/fcsrl_src/results/e169/main에 있다.

```bash
export PYTHONPATH=/home/jio/fcsrl_src/results/e113/accel-deps:/home/jio/fcsrl_src/FCSRL
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
py=/home/jio/fcsrl_src/.venv-skl191/bin/python
"$py" Yoo/experiments/e169/evaluate.py check
"$py" Yoo/experiments/e169/evaluate.py run --jobs 4
"$py" Yoo/experiments/e169/report.py
```

## 심사 후 세계 안 공기 맞춤

세계별로 두 정책만 맞추면 다섯 seed에서 모두 공통 공기 구간이 생긴다. 이 사후 추정에서 prefix148의 FCSRL 빼기 PPO-Lag 비용 차이는 seed 순서로 −3.68, −10.24, +2.66, −9.91, −20.24였다. 각 세계의 공기 구간이 달라 사전 추정량과 질문이 다르다. 배율을 올려도 실제 공기가 한 번 이상 줄어든 곡선은 20개 중 6개였으며, 보간 전에 실제 공기 순서로 정렬하고 중복 공기점은 비용 평균으로 합쳤다. [세계 안 공기 맞춤 사후 진단](within_world.csv)

e170의 같은 망, 고정 표현 대조에서 세계 안 공기가 겹친 교체 모델 8쌍 중 학습 표현 우위는 2쌍이었다. e169 사후 4/5의 원인은 특정하지 못했고 FCSRL의 표현 학습 효과로 귀속할 수 없다. [표현 제거 대조](../e170/README.md)
