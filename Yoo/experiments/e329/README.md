# 다른 기준 제어기에서 공급을 줄인 002 규칙의 FCSRL 전이

팀 main의 실험 #417에서 사전에 선택된 002 규칙이 개발 원본 및 재적합 공정에서 중립 피드백 대비 각각 2.41%, 3.05%의 공급 절감을 보였다. 이 규칙의 일곱 번의 3시간 조정을 현재 FCSRL의 매 15분 명령에 적용하고 같은 Park 차단을 거친다. 원본 코드의 012 규칙과 첫 3시간만 적용한 운전, 나머지 여섯 창만 적용한 운전을 사용한다. [규칙의 원 연구](https://github.com/UZO1226/Threemool/pull/417), [사전 설계](REFERENCES_AND_DESIGN.md), [제어와 검산](transfer.py)

~~~bash
bash Yoo/experiments/e329/run.sh /home/jio/fcsrl_src/results historical
~~~

원자료는 /home/jio/fcsrl_src/results/e329_repeat_transfer 에 저장한다. 과거와 개발 기간이 원 연구의 훈련 및 개발 날짜와 겹치므로 이 실험은 이미 정해진 규칙을 다른 제어기에 옮겼을 때의 평가다.
