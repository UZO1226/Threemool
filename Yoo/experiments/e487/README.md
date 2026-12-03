# 같은 시각의 최근 유사 관측으로 예측한 유입 부하와 구역 배분

|입력과 기간|현재값 유지|최근 같은 시각 평균|유사 날짜 가중 예측|
|---|---:|---:|---:|
|유입 부하 적합 (kg N/h)|16.58|30.64|24.18|
|유입 부하 확인 (kg N/h)|34.05|38.76|28.48|
|구역 비율 적합 (총변차거리)|0.07179|0.09922|0.07707|
|구역 비율 확인 (총변차거리)|0.10757|0.12281|0.10447|

표는 활성 날짜별 11전이 절대오차를 시드 안에서 평균하고 다섯 시드에 같은 가중치를 준 값이다. 유입과 배분 모두 같은 시각 평균보다 유사 날짜의 오차가 작은 시드는 양 기간 5/5였다. 현재값 유지보다 좋았던 시드는 각각 확인 4/5, 적합 0/5, 양 기간 공동 0/5였다. 사전 기준에 따라 이 두 예보를 공급 선택기에 추가하지 않는다. 같은 날짜가 여러 시드에서 쓰여 이 수를 독립적인 예보 검정으로 해석하지 않는다. [시드별 오차](by_seed.csv), [개별 예측 원점](losses.csv), [사용한 과거 시각과 가중치](neighbors.csv), [설계와 근거](REFERENCES_AND_DESIGN.md)

~~~bash
for seed in 10 11 12 13 14; do
  /home/jio/fcsrl_src/.venv-skl191/bin/python Yoo/experiments/e487/analogs.py /home/jio/fcsrl_src/results --seed "$seed"
done
/home/jio/fcsrl_src/.venv-skl191/bin/python Yoo/experiments/e487/analogs.py /home/jio/fcsrl_src/results
~~~
