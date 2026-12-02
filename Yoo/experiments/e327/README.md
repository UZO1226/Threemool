# 전날 조정이 다음 날 폭기 제어 효과에 미치는 영향

71번째 실험에서 고정한 폭기 제어 규칙을 이틀 동안 사용한다. 15분마다 FCSRL과 Park 차단이 동작하는 상태에서 첫날과 둘째 날의 추가 조정을 각각 켜거나 꺼서 네 운전을 짝지었다. 실제 양일 운전과 각 날의 효과를 따로 더한 예측의 공급 공기량 및 수질 차이를 비교한다. 시작일 00:12부터 다음 날 23:57까지의 191전이를 이으며 00:12에 공정 상태를 다시 시작하지 않는다. [사전 설계](REFERENCES_AND_DESIGN.md), [실행 및 경로 검산](consecutive.py)

~~~bash
bash Yoo/experiments/e327/run.sh /home/jio/fcsrl_src/results
~~~

원자료는 /home/jio/fcsrl_src/results/e327_consecutive 에 있다. 각 시드, 기간, 공정 아래 arm00, arm01, arm10, arm11은 첫날 및 둘째 날 조정을 각각 끄거나 켠 운전이다. 일일 규칙을 켠 날에도 발동 조건을 만족하지 않으면 추가 조정하지 않는다.
