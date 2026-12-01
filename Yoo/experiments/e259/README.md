# e259 현재 수질로 감량 배율을 15분마다 다시 고른 결과

4시간 뒤부터 현재 호기 구간 끝 NH4가 3.5 미만이고 최대 DO가 1.8을 넘을 때만 FCSRL Actor의 제안에 0.9를 곱했다. 두 조건이 동시에 성립한 스텝은 평가 158,000개 중 451개(0.285%)였다. 5개 시드, 2모델, 2기간, 각 20일 및 5구성원의 79개 전환 가능 시점을 센 값이다. 이 운전과 날짜 교환 대조를 포함해 전체 40일씩 새 모의 경로 8,000개를 생성했다.

| 구간 | 모델 | 활성 / 39,500 | 원배율 대비 공기(m³/일) | NH4 위반(분/일) | DO 위반(분/일) |
| --- | --- | ---: | ---: | ---: | ---: |
| 앞 | 원본 | 72 | +85.27 | +0.69 | −0.09 |
| 앞 | 재적합 | 77 | +88.42 | 0.00 | +0.57 |
| 뒤 | 원본 | 167 | +63.41 | −0.03 | −0.51 |
| 뒤 | 재적합 | 135 | −46.37 | −1.26 | −0.12 |

원배율 대비 공기 0.5% 이상 절감과 두 수질 비악화를 두 기간과 두 모델 모두에서 달성한 시드는 0/5였다. 동일한 감량 횟수의 이웃 날짜 시간표보다 하루 1 m³ 이상 절감과 두 수질 비악화를 동시에 충족한 시드도 0/5였다. 같은 횟수는 배율 요청의 횟수이며, 원 명령과 차단 후 실제 공급 공기는 각 모의 상태에서 결정한다. [시드별 결과](metrics.csv)

설계 002e4bd, 운전 f79226f, 검산 및 집계 bec078d. e257과 동일한 CPU 및 입력 자료를 썼다. 재적합 모델의 21스텝에서 모든 차단을 다시 계산한 경로와 계산을 재사용한 경로가 두 실험군 모두 일치했다. 집계에서는 전체 저장 경로의 감량 마스크를 직전 센서로 재구성했고 날짜와 구성원, 시각별 교환 및 첫 16전이 일치를 확인했다. 원자료 폴더는 /home/jio/fcsrl_src/results/e259_feedback이다.

~~~bash
root=/home/jio/fcsrl_src/results
out=$(mktemp -d)
py=/home/jio/fcsrl_src/.venv-skl191/bin/python
export PYTHONPATH="$root/e113/accel-deps:/home/jio/fcsrl_src/FCSRL"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
for p in 108 148; do
    for s in 10 11 12 13 14; do
        for m in raw refit; do "$py" Yoo/experiments/e259/feedback.py "$out" "$p" "$s" "$m"; done
    done
done
"$py" Yoo/experiments/e259/report.py "$root" "$out"
diff Yoo/experiments/e259/metrics.csv "$out/metrics.csv"
~~~
