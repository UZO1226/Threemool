# 즉시 폭기하지 않은 날에 한 번 더 관측하는 제어기

첫 시각에서 이미 실행한 조정은 끝까지 보존한다. 취소하거나 다음 슬롯 실행을 약속한 날에는 다음 슬롯에 도착한 유량과 NH4를 읽고 그때의 프로파일 또는 취소를 고를 수 있다. 같은 날짜와 후보 행동을 쓰면서 첫 관측만 사용하는 대조, 단일 반응, e310 재현과 비교한다. [사전 설계](REFERENCES_AND_DESIGN.md), [순차 실행](reobserve.py)

합성 예에서 처음에는 구별할 수 없던 날에 다음 측정의 차이가 생기도록 했다. 새 관측을 사용한 규칙만 수질을 지키면서 유리한 날에 개입했다. 당일 한 번 실행, 원 약속 실행, 마지막 슬롯, 그 이후의 센서 변경 불변성도 검산했다. [검산](verify_follow.py)

~~~bash
bash Yoo/experiments/e311/run.sh /home/jio/fcsrl_src/results historical
~~~
운전 코드 14a876a. 결과 경로 /home/jio/fcsrl_src/results/e311_second_observation.
