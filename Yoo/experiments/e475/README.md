# 같은 날짜의 같은 순서에서 감량과 증량의 폭을 따로 조정한 운전

e473의 유입 수준과 30분 변화에 따른 한 시간 공급 순서를 고정하고, 각 시점의 PI가 현재 FCSRL·Park 기본 공급에서 벗어날 수 있는 폭을 원래 값 또는 절반으로 둔다. 감량만 절반, 증량만 절반, 양쪽 절반 및 원래 양쪽 강도를 같은 초기 상태에서 비교한다. 시드 10 적합 원본의 네 폐루프 운전에서 기준 경로 재현과 변경된 최초 전이, 모든 선택 유량과 Park의 허용 범위를 확인했다. [사전 설계](REFERENCES_AND_DESIGN.md), [제어](dose.py), [물리 검산](audit.py)

~~~bash
bash Yoo/experiments/e475/run.sh /home/jio/fcsrl_src/results
/home/jio/fcsrl_src/.venv-skl191/bin/python Yoo/experiments/e475/audit.py /home/jio/fcsrl_src/results
~~~
