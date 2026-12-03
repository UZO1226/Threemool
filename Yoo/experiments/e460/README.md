# 복귀 후 공급량 추정에서 중간 센서와 남은 공급의 가치

복귀 후 모든 후보의 공급량이 같다는 대조와, 네 전이 후의 센서 또는 복귀 후 부피를 미리 제공한 세 진단을 비교한다. 상태를 주는 경우 기존 e459 회귀 계수와 남은 시간 비율을 유지한다. 모든 조건에서 상대 비용만 수정한다. e459의 실제 센서 예측 제어는 별도 운전 결과를 사용한다. [사전 설계](REFERENCES_AND_DESIGN.md), [선택 및 물리 평가](release.py)

~~~bash
bash Yoo/experiments/e460/run.sh /home/jio/fcsrl_src/results
/home/jio/fcsrl_src/.venv-skl191/bin/python Yoo/experiments/e460/verify.py /home/jio/fcsrl_src/results
~~~

시드 10의 적합 원본에서 실제 종료 상태를 직접 추출해 e459 함수로 선택한 지시가 공통 상태 진단과 일치했다. 복귀 후 공급 차이 0 및 전부 제공 조건도 각각 e459와 e458의 대응 지시를 재현했다. 시드별 원자료는 e460_release_information 아래에 저장한다.
