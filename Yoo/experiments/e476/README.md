# 날짜마다 보정 폭과 공급 순서를 달리할 수 있을 때의 사후 여지

|날짜별로 고를 수 있는 후보|적합 /5|확인 /5|두 기간 공동 /5|최대 이틀 제외에도 공동 /5|
|---|---:|---:|---:|---:|
|e473 순서에서 보정 폭 4개|0|2|0|0|
|원래 폭의 순서 11개|4|5|4|2|
|원래 순서와 완화 폭 3개, 총 14개|4|5|4|3|

같은 학습 순서의 폭만 바꾸면 미래 결과를 알아도 적합 기간에 0.5%를 달성한 시드는 없었다. 수질이 가능한 시드 13의 적합 최대 최소 절감은 0.369%였고, 나머지 네 시드는 수질을 지키는 해도 없었다. 기존 11개에 완화 폭 세 가지를 더하면 확인의 다섯 시드 모두 최대 최소 절감률이 증가했지만 원래 양 기간 판정은 그대로였다. 후보 수만 같은 고유량 세 번 순서 대조 네 집합도 원래 두 기간 4/5였다. 날짜별 사후 배정에 대한 시험이며 폭 후보의 기준 순서는 e473의 보간 유입 농도에 의존한다. 이 고정 순서를 위한 폭 선택기는 학습하지 않는다. [최대 최소 절감 및 가능성](bounds.csv), [물리 지표](metrics.csv), [날짜별 실제 배정](witness.csv), [설계 및 검산](REFERENCES_AND_DESIGN.md)

~~~bash
for seed in 10 11 12 13 14; do OPENBLAS_NUM_THREADS=1 /home/jio/fcsrl_src/.venv-skl191/bin/python Yoo/experiments/e476/opportunity.py /home/jio/fcsrl_src/results --seed "$seed"; done
/home/jio/fcsrl_src/.venv-skl191/bin/python Yoo/experiments/e476/opportunity.py /home/jio/fcsrl_src/results
~~~
