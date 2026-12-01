# e262 실측 운전의 공기 변화폭을 사용한 제어

108일 운전 기록의 하루 안 연속된 15분 유량에서 증가 5,670건, 감소 4,590건을 분리했다. 변화량 절댓값의 90백분위는 각각 476.44와 605.92 m³/h였다. 제어기는 직전 실행 유량을 기준으로 이번 FCSRL Actor 제안을 제한한 뒤 Park 차단을 적용한다. 이 범위는 운전 기록의 분포에서 정한 값이다. 실제 장비의 최대 변동 속도와 일치하는지는 검증하지 않았다.

선별에만 사용한 첫 20일에서는 기준 Actor 제안 중 14.6~24.5%가 1 m³/h 초과 보정 대상이었다. 각 시드와 모델에서 20일 모두 보정 대상이 발생해 적용 범위 기준을 5/5시드가 통과했다. 이는 기준 궤적에서 제안이 바뀔 수 있는 횟수다. 새 제어기의 실제 궤적에서는 아래와 같이 수질, 공기와 실행 유량의 변동을 구했다. [선별 결과](support.csv), [효과 판정 기준](REFERENCES_AND_DESIGN.md)

## 폐루프 결과

양방향 제한은 190,000개 제안 중 9,010개에서 상승을, 36,575개에서 하강을 1 m³/h 넘게 보정했다. 차단을 거친 실제 공기 유량의 15분 평균 절대 변화는 원 정책 407.81, 상승만 제한 407.54, 양방향 제한 369.42 m³/h였다. 양방향 제한이 실제 유량 변동을 9.41% 줄였다. 변동 감소가 송풍기 소비 전력이나 마모를 줄이는지는 측정하지 않았다.

표의 상대 공기 절감과 위반 시간 차이는 5개 시드의 평균이다. 위반 시간은 양방향 제한에서 해당 대조를 뺀 분/운전일이다. 각 운전일에는 95번의 15분 제어가 있다.

| 대조 | 기간 | 공기 절감 원본/재적합 (%) | NH4 위반 차이 원본/재적합 (분) | DO 위반 차이 원본/재적합 (분) |
| --- | --- | ---: | ---: | ---: |
| 원 정책 | 앞 | −1.11 / −1.65 | −1.89 / −7.38 | +0.69 / −3.03 |
| 원 정책 | 뒤 | +1.01 / +0.44 | −2.07 / −2.70 | −0.21 / −0.39 |
| 상승만 제한 | 앞 | −1.42 / −1.60 | −1.32 / −7.62 | +0.60 / −4.29 |
| 상승만 제한 | 뒤 | +0.90 / +0.42 | −2.19 / −2.43 | −0.15 / +0.48 |

뒤 기간에는 원 정책보다 두 수질과 공기가 평균적으로 모두 개선됐다. 원본에서 3/5, 재적합에서 2/5가 원 정책 대비 실용 기준을 만족했지만 둘 다 만족한 시드는 14 하나였다. 앞 기간에는 두 모델 각각 0/5였고 두 기간에 걸친 통과는 0/5였다. 뒤 기간에 두 모델 모두에서 상승만 제한한 대조를 이긴 시드도 0/5였다. [시드별 수치](metrics.csv), [제안과 실행 동작](operation.csv), [판정](verdict.csv)

모든 조건에서 100개 에피소드의 날짜와 구성원, 첫 실측 유량, 직전 실행량, 양방향 보정 식을 원자료와 대조했다. 40개 궤적 파일을 보관한 TRAJECTORY_SHA256SUMS의 SHA256은 1315fde231a8c77ab62c7d2e23fff1240c4992e39bbc1bfcec04ab033ad96cb0이다.

## 재현

설계 e153adf, 선별 2e68f07, 폐루프 운전 77e1586, 집계 a653f66. 두 기간에 108일 Actor, 차단, 평가 모델을 그대로 적용한다. 각 기간의 40일을 기존 비교 경로와 같은 배치로 운전하고 뒤 20일 100개 에피소드만 보존한다. 앞 기간 원배율은 e201, 뒤 기간 원배율은 e260에서 가져온다. 연구실 서버 저장소는 /home/jio/fcsrl_src/results/e262_rate다. 원 센서 TSV의 SHA256은 0a8d06be567d012f5d3791763c9d910c83aac4787d5183a7a505c9b4fc7c9a82이다.

~~~bash
set -eu
root=/home/jio/fcsrl_src/results
out=$(mktemp -d)
py=/home/jio/fcsrl_src/.venv-skl191/bin/python
exp=Yoo/experiments/e262
export PYTHONPATH="$root/e113/accel-deps:/home/jio/fcsrl_src/FCSRL"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
"$py" "$exp/screen.py" "$root" "$out"
diff "$exp/limits.csv" "$out/limits.csv"
diff "$exp/support.csv" "$out/support.csv"
"$py" "$exp/operate.py" "$out" early 10 raw --probe
for period in early late; do
    for seed in 10 11 12 13 14; do
        for world in raw refit; do "$py" "$exp/operate.py" "$out" "$period" "$seed" "$world"; done
    done
done
"$py" "$exp/report.py" "$root" "$out"
~~~
