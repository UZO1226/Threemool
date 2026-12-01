# e262 실측 운전의 공기 변화폭을 사용한 제어

108일 운전 기록의 하루 안 연속된 15분 유량에서 증가 5,670건, 감소 4,590건을 분리했다. 변화량 절댓값의 90백분위는 각각 476.44와 605.92 m³/h였다. 제어기는 직전 실행 유량을 기준으로 이번 FCSRL Actor 제안을 제한한 뒤 Park 차단을 적용한다. 이 범위는 운전 기록의 분포에서 정한 값이다. 실제 장비의 최대 변동 속도와 일치하는지는 검증하지 않았다.

선별에만 사용한 첫 20일에서는 기준 Actor 제안 중 14.6~24.5%가 1 m³/h 초과 보정 대상이었다. 각 시드와 모델에서 20일 모두 보정 대상이 발생해 적용 범위 기준을 5/5시드가 통과했다. 이는 기준 궤적에서 제안이 바뀔 수 있는 횟수다. 새 제어기가 운전한 뒤의 수질과 공기는 별도로 계산한다. 현재 양방향 제한과 상승만 제한한 대조의 전체 경로를 생성하고 있다. [선별 결과](support.csv), [효과 판정 기준](REFERENCES_AND_DESIGN.md)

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
