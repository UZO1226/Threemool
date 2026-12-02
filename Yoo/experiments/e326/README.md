# 당일과 다음 날 오전 6시 12분의 제약을 함께 배우는 폭기 시각 제어기

FCSRL과 Park의 15분 운전은 유지한다. 하루에 한 번, 최대 14개 시각 중 하나에서 3시간 폭기 조정을 시작할 수 있다. 제어기는 훈련에서 각 후보가 당일 및 다음 날 아침까지 실제 모의 공정에 남긴 공기와 수질 변화를 비교한다. 같은 후보에서 당일에만 적합한 규칙, 아침까지의 합계에만 적합한 규칙을 대응 대조로 둔다. [사전 설계](REFERENCES_AND_DESIGN.md), [물리 비용 수집](training.py), [학습과 평가](control_horizons.py)

원래 84일 중 익일이 확인 기간인 마지막 날을 제외한다. 적합 기간의 평가 주와 당일 또는 익일이 겹치는 날도 세 방법 모두 학습에서 제외한다. 각 주 제외 시 학습에 쓰이는 날짜는 75일 또는 76일이고 확인용 학습은 83일이다. 합성에서 한 기간 단독 최선이 다른 기간의 수질을 위반할 때, 공동 제어기는 두 기간에서 모두 허용되는 제3의 행동을 골랐다. 두 기간의 최선이 같으면 세 방식 모두 그 행동을 골랐다. 고정 시작 시각 18:12와 19:42에서 세 프로파일을 시드 10의 60개 경로에 적용해 당일 및 30시간의 구성원별 네 비용이 e325의 별도 연속 운전과 일치하는지 확인했다. [비용 검산](check_training.py)

~~~bash
bash Yoo/experiments/e326/prepare.sh /home/jio/fcsrl_src/results
bash Yoo/experiments/e326/run.sh /home/jio/fcsrl_src/results historical
~~~

원시 저장 위치는 /home/jio/fcsrl_src/results/e326_joint_horizons 다.
