# 동결한 FCSRL 상태 표현을 사용해 남은 공급 순서를 고르는 제어

e463의 기간 평균 목적과 아홉 운전 입력에 현재 관측의 다섯 성분을 추가한다. 체크포인트가 보는 동일한 관측의 원래 값, 새로 초기화한 동일 구조 상태 인코더, 기존 FCSRL 상태 인코더를 비교한다. 변환은 현재 시점에 30시간 결과까지 완료된 과거 활성 측정만으로 적합한다. 표현과 차단기는 고정하고 11개 공급 순서에 대한 선호도만 재학습한다. [설계 및 원 구현](REFERENCES_AND_DESIGN.md), [학습과 실제 제어](encode.py)

~~~bash
bash Yoo/experiments/e468/run.sh /home/jio/fcsrl_src/results
/home/jio/fcsrl_src/.venv-skl191/bin/python Yoo/experiments/e468/verify.py /home/jio/fcsrl_src/results
~~~

성분 투영의 직교성과 학습 경로 첫 관측의 단독 및 배치 변환 일치를 검산한다. 실제 정책이 받은 관측은 e449 제어 루프에서 원시 센서와 대조한다. 원자료는 e468_frozen_state_policy 아래에 시드별로 보관한다.

시드 10 적합 원본에서 세 추가 표현의 120전이 운전과 기준 지시 재현을 확인했다. 사용한 DARROW 관측 정규화기는 통계 갱신 함수와 값 변환 함수가 분리되어 있다. 각 변환 후 훈련 때의 평균, 산포와 표본 수가 그대로인지 비교한다.
