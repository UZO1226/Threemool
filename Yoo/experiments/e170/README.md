# e170 같은 구조의 학습 표현과 고정 표현에서 모델 이동 비용

원래 e74가 사용한 13개 입력, 구역 공기 상한, 표본 행동, NH4 비용 정의로 학습 표현과 고정 표현을 비교했다. 10개 seed 쌍, 공정 모델 2개, 정책 배율 5개, 날짜 33일, 구성원 5개, 행동 난수 3개로 총 99,000 모의 일이다. 전체 200조건이 정상 종료됐다. 원배율 기준의 표는 10개 seed 평균이다.

| 모델 | 정책 | 공기 m³/일 | NH4 비용 스텝/일 | NH4 초과 mg h/L | DO 위반 분/일 |
| --- | --- | ---: | ---: | ---: | ---: |
| 학습 모델 e63 | 고정 표현 | 59,605 | 5.67 | 3.28 | 35.31 |
| 학습 모델 e63 | 학습 표현 | 56,456 | 6.22 | 3.49 | 32.85 |
| 교체 모델 prefix148 | 고정 표현 | 87,470 | 17.21 | 18.11 | 26.78 |
| 교체 모델 prefix148 | 학습 표현 | 87,572 | 20.21 | 20.14 | 24.89 |

**사전 판정은 보류다.** 비용을 열기 전에 확인한 공기 범위 교집합은 학습 모델 6/10쌍, 교체 모델 8/10쌍이었다. 두 모델 모두에서 범위가 겹친 쌍은 6개였다. 5일 달력 블록과 seed의 짝 재표집 2,000회 중 10회(0.5%)만 표본 전체를 지원했다. 95% 기준 미달로 전체 10쌍의 비용차 구간을 표시하지 않는다. 교체 모델에서 지원되는 8쌍 중 FCSRL 비용이 낮은 쌍은 2개였고 나머지 6쌍에서는 높았다. 이 부분집합은 전체 10쌍의 추정량을 대신할 수 없다. e50 정책의 사후 우위가 e74 표현 대조에서 재현됐다고 주장할 근거가 없다.

10월 1일부터 11월 9일 사이 e74 고유 보호 블록 7일을 제외했고, 겨울과 시험은 사용하지 않았다. 공기 배율을 올려도 실제 평균 공기가 한 번 이상 줄어든 곡선은 e63에서 17/20, prefix148에서 19/20이었다. e74의 비용은 순간 NH4 초과 또는 당일 누적 NH4 예산 초과다. e169의 NH4 및 DO 지시값 합과 비용 절대값을 합치지 않는다. 날짜와 구성원은 같은 공정에서 나왔고 현장 행동 비교가 아니다.

설계 642178a, 실행 6775405. 원래 코드 및 가속 재생의 두 모델 하루 전체 상태별 비교 통과. 결과 폴더 /home/jio/fcsrl_src/results/e170/main, 원자료는 각 조건의 dates, air, nh4, do 시간 경로 NPZ다. [설계](REFERENCES_AND_DESIGN.md), [공기 범위 전용 점검](air_support.csv), [seed별 비용 차](seed_effects.csv), [전체 곡선](curves.csv), [전체 추정량](metrics.csv)

```bash
export PYTHONPATH=/home/jio/fcsrl_src/results/e113/accel-deps:/home/jio/fcsrl_src/FCSRL
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
py=/home/jio/fcsrl_src/.venv-skl191/bin/python
"$py" Yoo/experiments/e170/evaluate.py check
"$py" Yoo/experiments/e170/evaluate.py run --jobs 4
"$py" Yoo/experiments/e170/report.py air
"$py" Yoo/experiments/e170/report.py score
```
