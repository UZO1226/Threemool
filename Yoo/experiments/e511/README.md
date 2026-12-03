# 후반 최대 두 칸의 수정 이득을 과거 결정 오차로 보정

첫 45분 실측값으로 e500 제어기의 추천을 재현하고, 그 추천에서 최대 두 칸 다른 후보의 당일과 30시간 비용을 구한다. 과거 각 날짜에서 그때 도착한 자료로 똑같이 추천해 본 뒤, 실제 후보 간 차이가 예측과 얼마나 달랐는지 날짜별로 모은다. 무보정, 수정 칸 수별 보정, 같은 수정 칸 수 안의 1위와 나머지를 구분한 보정을 원 계획 유지와 비교한다. 인공 날짜에서 평가일과 인접일의 정답을 극단값으로 바꿔도 예정된 과거 날짜 하나의 잔차만 쓰는 것과 순위별 보정량을 독립 계산으로 대조했다. [사전 설계](REFERENCES_AND_DESIGN.md), [제어기와 시간 경계 검산](calibrate.py)

~~~bash
bash Yoo/experiments/e511/run_one.sh /home/jio/fcsrl_src/results --check
bash Yoo/experiments/e511/run_one.sh /home/jio/fcsrl_src/results --seed 10 --pilot
bash Yoo/experiments/e511/run.sh /home/jio/fcsrl_src/results
~~~

시드 10에서 원본·재적합 모형의 83일 분기가 모두 준비된 뒤 적합 원본 12일을 예비 운전했다. 원 계획 유지가 e500 명령과 일치했고, 네 방법에서 보관 분기의 선택 및 120전이가 각각 시간순 폐루프 운전과 일치했다. 다섯 시드 본평가를 시작했다. e506과 같은 과거 분기는 시드별 잠금과 검산된 보관본을 공유한다.
