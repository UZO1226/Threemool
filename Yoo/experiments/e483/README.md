# 유입 부하와 앞 30분의 공정 반응으로 나눈 공급 규칙의 상한

|부하와 함께 사용한 입력|적합 /5|확인 /5|한 규칙으로 두 기간 /5|
|---|---:|---:|---:|
|부하만|1|5|1|
|NH4 증가 여부|4|5|2|
|같은 날 다른 구성원의 NH4 증가 여부|3|5|2|
|최대 DO 증가 여부|3|5|2|
|두 15분 사이 실제 공급 증가 여부|3|5|2|

부하 경계와 각 구간의 공급 순서를 미래 결과까지 보고 골랐다. 같은 규칙으로 두 기간을 통과한 시드는 네 가지 반응 분기 모두 12와 14였다. 시드 13의 부하와 NH4 규칙은 여덟 조건에서 적어도 0.604% 절감했지만 확인 원본의 30시간 NH4 초과가 0.25분/일 늘어 탈락했다. 12일과 다섯 구성원의 평균이므로 실제로 관측한 분해능은 15분이다. NH4가 오른 구성원을 정확히 구분한 것이 공동 통과의 원인이라고 이 대조로 주장할 수 없다. 결과는 하나의 고정 규칙에 대한 사후 계산이며 e482처럼 날마다 다시 적합하는 제어는 별도로 평가한다. [조건별 물리량](metrics.csv), [문턱과 선택된 공급 순서](bounds.csv), [설계](REFERENCES_AND_DESIGN.md), [전수 최적화 및 적합 시드 10 독립 검산](bounds.py)

~~~bash
for seed in 10 11 12 13 14; do
  OPENBLAS_NUM_THREADS=1 /home/jio/fcsrl_src/.venv-skl191/bin/python Yoo/experiments/e483/bounds.py /home/jio/fcsrl_src/results --seed "$seed"
done
/home/jio/fcsrl_src/.venv-skl191/bin/python Yoo/experiments/e483/bounds.py /home/jio/fcsrl_src/results
~~~
