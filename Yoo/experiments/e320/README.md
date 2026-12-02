# 같은 배정 규칙에서 후보 제어기만 다시 학습하면 무엇이 달라지는가

각 시드에서 평가 주를 먼저 제외하고, 남은 기간의 짝수 주로 후보를 만들고 홀수 주로 배정을 배운다. 주방법은 이 후보를 그대로 운전에 쓰고, 대응 대조는 두 집단을 합쳐 후보만 다시 학습한다. 두 조건에서 후보 번호는 동일한지 확인하고 실제 폭기 일정과 수질을 비교한다. 주 역할을 바꾼 결과도 함께 보관한다. [설계](REFERENCES_AND_DESIGN.md), [제어 구현과 검산](frozen.py)

~~~bash
bash Yoo/experiments/e320/run.sh /home/jio/fcsrl_src/results historical
python3 Yoo/experiments/e320/compare.py /home/jio/fcsrl_src/results/e320_frozen_candidates fit check
~~~

각 실행에서 선택 문턱과 후보 번호를 대조하고 후보별 제안을 별도 계산해 두 공정의 실제 일정과 대조한다. 합친 주로 학습한 후보는 같은 날짜의 e317 저장본과 파라미터까지 비교한다.
