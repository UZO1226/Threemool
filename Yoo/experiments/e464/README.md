# 같은 기간에 학습한 제어와 다른 기간으로 옮긴 제어의 수질 및 공급

2021년 5~7월의 앞 12일과 7~8월의 뒤 12일에서 각각 같은 e463 제어를 학습했다. 학습 도중에 해당 기간 모의 후보들의 실제 결과를 사용하므로 같은 기간 성과는 재적합 결과다. 학습한 계수를 고정해 양 기간의 운전 시점 관측에 적용했다. 다음 기간에서 이전 기간으로 옮기는 경우는 역방향 진단이다. 평가 물리량과 시드 통과 기준은 e463과 같다. [사전 설계](REFERENCES_AND_DESIGN.md), [계수 고정과 정책 평가](transfer.py)

~~~bash
bash Yoo/experiments/e464/run.sh /home/jio/fcsrl_src/results
/home/jio/fcsrl_src/.venv-skl191/bin/python Yoo/experiments/e464/verify.py /home/jio/fcsrl_src/results
~~~

시드 10의 양 학습 기간과 두 평가 기간, 두 모형에서 관측을 행렬로 한 번에 변환한 지시와 표준화 입력에 기울기와 절편을 따로 적용한 지시가 일치했다. 원자료는 e464_locked_period_policy 아래에 보관한다.
