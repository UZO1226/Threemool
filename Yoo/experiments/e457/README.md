# 과거 사례와 현재 센서값의 차이로 후보 간 공급 공기량 차이를 보정한 운전

같은 과거 사례에서 공급 순서를 바꾸면 당일과 30시간 공기량이 얼마나 달라졌는지 구한다. 주방법은 그 차이의 이웃 평균에 현재 센서 입력과 이웃 센서 입력 사이의 회귀 예측 차이를 더한다. 비교군은 기존 이웃 평균과 릿지 회귀 단독이다. 기존 11개 공급 순서와 Park 차단, 수질 추정과 판단 기준을 고정했다. [사전 설계와 선행 연구](REFERENCES_AND_DESIGN.md), [공기량 차이 보정](adjust.py)

~~~bash
bash Yoo/experiments/e457/run.sh /home/jio/fcsrl_src/results
/home/jio/fcsrl_src/.venv-skl191/bin/python Yoo/experiments/e457/verify.py /home/jio/fcsrl_src/results
~~~

시드 10 적합 기간의 원본 모형에서 기존 방법의 공급 순서와 120전이 전체 경로를 보관 자료와 대조했다. 같은 날짜에서 회귀 단독 및 이웃 보정 제어의 직접 모의 운전도 마쳤다. 과거 자료가 충분한 결정마다 보정식 두 표현이 일치하고, 세 수질 비용 예측과 기준 순서의 공기 비용이 그대로임을 확인했다.
