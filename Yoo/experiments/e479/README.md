# 앞 30분 뒤 관측한 유입 부하에 따라 모형 간 절감 손실을 줄이는 공급 제어

같은 날 양 공정에 같은 공급 순서를 적용한다. 운전 전에 결과를 알 수 있었던 과거 날짜만 사용해 유입 부하 구간별로 한 가지 순서를 배정한다. 원본 공정 단독, 재적합 공정 단독, 두 공정의 가장 작은 절감 최대화, 각 공정 단독 최적 대비 가장 큰 절감 손실 최소화의 네 방법을 비교한다. 각 방법의 과거 선택은 원 경로에서 다시 집계하며, 평가에서는 선택한 순서를 FCSRL과 Park 차단기에 실제로 적용해 다음 날까지 재현한다. [설계와 근거](REFERENCES_AND_DESIGN.md), [과거 자료에서 규칙 선택](allocation.py), [폐루프 운전](control.py), [원자료 검산](verify.py)

~~~bash
bash Yoo/experiments/e479/run.sh /home/jio/fcsrl_src/results
/home/jio/fcsrl_src/.venv-skl191/bin/python Yoo/experiments/e479/verify.py /home/jio/fcsrl_src/results
~~~
