# e257 4시간 뒤 지속 감량의 효과

원배율 FCSRL Actor와 Park 차단으로 첫 4시간을 운전한 뒤 배율을 0.9로 바꿨다. 전체 4,000개 모의 경로를 종료까지 새로 실행했다. 뒤 20일 평가에서 원배율 대비 평균 공기는 네 조건 모두 줄었으나, 0.5% 이상 절감하면서 두 위반 시간이 늘지 않은 같은 시드는 네 조건 공통 0/5였다. 표의 차이는 하루 원배율 대비 시드 평균이다.

| 기간 | 모델 | 공기(m³) | NH4 위반(분) | DO 위반(분) |
| --- | --- | ---: | ---: | ---: |
| 앞 | 원본 | −928.14 | −0.39 | −1.17 |
| 앞 | 재적합 | −1,374.76 | +1.98 | −1.17 |
| 뒤 | 원본 | −523.58 | +2.76 | −0.75 |
| 뒤 | 재적합 | −1,503.31 | +4.14 | −0.33 |

첫 스텝부터 0.9를 적용한 기존 운전 대비 증분도 모델에 따라 공기 차이의 부호가 달랐다. 폐루프에서 배율을 늦게 바꾸는 것만으로 NH4 악화를 피하기 어려웠다. 첫 16스텝의 명령, 실행 공기와 수질은 기준과 원소별로 같았고, 종료 시점별 직접 적분과 독립적으로 에피소드 평균을 빼서 40개 비교 셀의 세 변수를 검산했다. [전체 시드와 대조](metrics.csv)

설계 47f34a1, 운전 0c34945, 집계 4b539ed. e201과 같은 검증 자료, 시드 10~14, 5개 모형 구성원, 95전이, CPU를 썼다. 원본 및 재적합 모델의 모의 수질 문턱은 각각 NH4>4와 구역 최대 DO>2다. 원자료는 /home/jio/fcsrl_src/results/e257_delayed에 있다.

~~~bash
root=/home/jio/fcsrl_src/results
out=$(mktemp -d)
py=/home/jio/fcsrl_src/.venv-skl191/bin/python
export PYTHONPATH="$root/e113/accel-deps:/home/jio/fcsrl_src/FCSRL"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
for p in 108 148; do
    for s in 10 11 12 13 14; do
        for m in raw refit; do "$py" Yoo/experiments/e257/delayed.py "$out" "$p" "$s" "$m"; done
    done
done
"$py" Yoo/experiments/e257/report.py "$root/e201" "$out"
diff Yoo/experiments/e257/metrics.csv "$out/metrics.csv"
~~~
