# 센서로 폭기를 판단할 일일 시각과 후속 반응의 공동 학습

하루의 평가 시각과 후속 반응을 함께 고른다. 그 시각까지 들어온 유량과 유입 NH4로 개입 취소, 즉시 또는 다음 슬롯의 3시간 폭기를 선택한다. 순차 대조는 먼저 무조건부 운전에서 좋은 시각을 고른다. 취소만 허용한 공동 학습과 매일 같은 일정을 수행하는 고정 대조도 평가한다. [사전 설계](REFERENCES_AND_DESIGN.md), [학습 코드](inspection.py)

합성 자료에서 순차 방식은 작은 이득이 있는 첫 시각을 골랐고 공동 학습은 세 번째 시각을 골라 관측에 따라 격일로 개입했다. 외부 평가 주 비용과 입력 변화, 선택 뒤 미래 입력 변화에 대한 불변성을 확인했다. 실행 커밋 c02b2b3. 서버 결과 경로 /home/jio/fcsrl_src/results/e310_joint_inspection. [검산](verify_inspection.py)

~~~bash
bash Yoo/experiments/e310/run.sh /home/jio/fcsrl_src/results historical
~~~
