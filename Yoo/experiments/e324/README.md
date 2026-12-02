# 15분 FCSRL 운전에서 90분마다 한 번의 폭기 개입을 시작할 수 있는 제어

관측과 시작 가능 시간 격자를 분리해 비교한다. 하루 최대 한 펄스, 3시간 길이, 2개 90분 배율, 매 15분 FCSRL과 Park는 모두 같다. 실제 정책은 유입 부하를 읽을 수 있는 시각만 검사하고 당일 한 번 실행하면 이후 발동하지 않는다. [설계](REFERENCES_AND_DESIGN.md), [3시간 펄스의 새 시각별 물리 비용](grid_data.py), [배정 학습과 실운전](control.py)

합성 입력에서 앞 격자는 접근할 수 없는 마지막 78번 전이를 뒤 격자 제어기가 골랐다. 부하 교차가 여러 번 생겨도 첫 한 번만 실행했고, 무개입과 마지막 3시간 펄스의 95개 전이별 실제 배율을 직접 구성한 배열과 비교했다. 각 훈련일의 기준 공기량은 기존과 일치해야 하고, 매 배치의 마지막 시각에서 뒤 증량을 직접 운전한 효과도 같은 날 분기 시뮬레이션과 일치해야 새 비용을 저장한다.

~~~bash
bash Yoo/experiments/e324/prepare.sh /home/jio/fcsrl_src/results
bash Yoo/experiments/e324/run.sh /home/jio/fcsrl_src/results historical
~~~

원시 저장 위치는 /home/jio/fcsrl_src/results/e324_interleaved_starts 다. 84 학습일의 비용 수집은 확인 및 개발 기간 결과를 읽지 않는다.
