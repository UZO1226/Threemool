# 차단 후 가능한 다음 15분의 실제 공급 차이로 후반 계획을 선택

시드 10 적합 원본 예비 운전에서 e500 실측 기준 명령과 120전이를 재현했다. 후반 세 명령을 고르는 순간의 두 허용 유량을 보관 분기와 대조한 후, 즉시 공급 차이를 과거 비용에서 현재 값으로 교체하고, 과거 이웃을 고를 때 현재 차단 후 보정 폭을 추가하는 두 요인을 비교한다. [설계](REFERENCES_AND_DESIGN.md), [구현](delivery.py)

~~~bash
bash Yoo/experiments/e503/run.sh /home/jio/fcsrl_src/results
~~~
