# e258 중간 관측으로 하루의 남은 감량을 선택한 결과

첫 4시간을 공통 원배율로 운전하고, 그때까지의 수질 및 실행 이력으로 이후 0.9 배율 또는 원배율 유지 중 하나를 택했다. 앞 20일의 두 모델 수질 제약을 적용하자 선택된 규칙은 항상 원배율 유지였다. 같은 방식으로 학습한 초기 센서 및 고정 대조도 모두 원배율 유지를 골랐다. 평가 2,000개 경로에서 추가 감량은 0회였고, 공기 및 두 수질 변화는 정확히 0이었다. 4/5시드의 절감 및 고정 대조 대비 개선 기준은 0/5였다.

사용 가능한 센서에 정보가 없다고 판정한 결과는 아니다. 여섯 가지 경로 특성 중 하나의 문턱으로 남은 79스텝 전부의 감량을 결정하고, 앞 20일에 두 수질을 보존하도록 한 제한에서 원배율을 넘는 규칙을 선택하지 못했다. 20개 평가 셀의 마지막 NH4와 DO, 한 시간 변화량을 원 트레이스에서 다시 읽어 일치함을 확인했다. [학습된 규칙](rules.csv), [전체 평가](metrics.csv)

설계 946cb27, 실행 26c5781. CPU와 e257의 모의 경로, e201 기준 기록 및 원 센서 자료를 사용한다. 원자료 폴더는 /home/jio/fcsrl_src/results/e258_history다.

~~~bash
root=/home/jio/fcsrl_src/results
out=$(mktemp -d)
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /home/jio/fcsrl_src/.venv-skl191/bin/python Yoo/experiments/e258/history.py "$root" "$out"
diff Yoo/experiments/e258/verdict.csv "$out/verdict.csv"
~~~
