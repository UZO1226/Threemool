# 늦은 감량을 한 번에서 멈출지 추가할지 선택하는 범위

|선택 가능한 경로|같은 날짜 공통으로 적합 /5|같은 날짜 공통으로 확인 /5|경로와 모형마다 자유롭게 적합 /5|경로와 모형마다 자유롭게 확인 /5|
|---|---:|---:|---:|---:|
|첫 감량 후 중지 또는 최대 네 번|0|1|0|1|
|위 두 경로 및 감량 생략|0|1|0|3|
|위 세 경로 및 유량 조건 없는 네 번 감량|0|3|0|3|

두 기간 공동은 모든 조합에서 0/5였다. 시드 및 기간별로 다른 사후 최적 배정을 허용하고 두 모형의 실제 결과를 완벽히 알아도 네 가지 중 선택하는 규칙만으로는 적합 기간의 요건을 달성할 수 없었다. 이에 따라 이 네 후보의 선택기는 학습하지 않는다. 모든 가능해에서 원 경로의 공급 및 수질을 재집계했고, 독립 가능성 문제로 0.5% 여부를 대조했다. [정수 최적값 및 완화 상한](bounds.csv), [기간 및 시드 판정](by_seed.csv), [가능했던 경로별 배정](witness.csv)

추가 진단에서는 적합 30시간의 공정과 시드 10조건 중 DO 초과 시간만 최소화하더라도 무개입보다 긴 조건이 5개, NH4는 5개였다. 네 후보 중 실제 경로가 처음 갈라지기 전까지 쌓인 초과만으로도 이 DO 5개 전부와 NH4 2개는 기준을 초과했다. 끝까지 갈라지지 않은 경로는 30시간 전체가 공통 경로다. 반면 감량을 규칙상 처음 허용한 시각까지만 남기면 이 하한이 양수인 조건은 없었다. 허용 시각과 실제 행동 시각에 차이가 있었고, 이 차이를 줄이는 방법이 수질을 개선하는지는 별도 운전이 필요하다. [지표별 하한](timing.csv), [후속 진단 설계](REFERENCES_AND_DESIGN.md)

~~~bash
for seed in 10 11 12 13 14; do
  for script in opportunity timing; do
    OPENBLAS_NUM_THREADS=1 /home/jio/fcsrl_src/.venv-skl191/bin/python "Yoo/experiments/e489/$script.py" /home/jio/fcsrl_src/results --seed "$seed"
  done
done
for script in opportunity timing; do /home/jio/fcsrl_src/.venv-skl191/bin/python "Yoo/experiments/e489/$script.py" /home/jio/fcsrl_src/results; done
~~~
