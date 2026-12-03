# 조정 중 및 기본 제어 복귀 후의 공급 공기량 차이가 행동 선택에 미치는 영향

같은 날짜, 모형, 구성원의 11개 후보와 0번 후보를 짝지어 세 구간의 실제 공급량을 적분했다. e451의 이웃 예측 중 한 구간 또는 여러 구간만 실제 부피 차이로 바꿨다. 기준 순서의 공기량 및 독립적인 수질 비용 추정, 공통 순서 선택은 동일하다. [구간 정의 및 사전 설계](REFERENCES_AND_DESIGN.md), [구간 적분과 판단](phases.py)

~~~bash
bash Yoo/experiments/e458/run.sh /home/jio/fcsrl_src/results
/home/jio/fcsrl_src/.venv-skl191/bin/python Yoo/experiments/e458/verify.py /home/jio/fcsrl_src/results
~~~

시드 10 적합 원본에서 추정 구간의 합은 e451의 공급 순서별 부피 차이와, 실제 구간의 합은 원시 경로의 직접 적분과 일치했다. 여덟 선택 중 양 끝 조건의 모든 날짜별 지시가 e456과 일치했다. 다섯 시드 원자료는 e458_phase_volume_information 아래에 저장한다.
