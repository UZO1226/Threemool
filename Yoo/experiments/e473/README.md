# 같은 날 같은 후반 공급을 선택하는 유입 기반 제어

기존 개입이 시작되고 30분이 지났을 때, 같은 날 모든 모의 구성원과 두 공정에 공통인 네 시점 공급 순서를 결정한다. 앞선 동결된 운전의 기간별 수질과 공기 결과로만 선호도를 정한다. 결정 시각만 쓴 경우, 해당 시각의 유입 유량과 유입 암모늄까지 쓴 경우, 두 측정의 직전 30분 변화까지 쓴 경우를 비교한다. [근거 및 평가 기준](REFERENCES_AND_DESIGN.md), [실행 코드](daily.py)

시드 10 적합 원본에서 실시간 유입 두 채널을 동일 시점의 유입 기록과 대조했다. 같은 날짜 구성원마다 세 정책의 명령이 각각 같았고, 해당 순서의 120개 전이가 별도로 보관한 분기 모의 운전과 일치했다. 전체 운전 원자료는 e473_daily_inflow_policy에 보관한다.

~~~bash
bash Yoo/experiments/e473/run.sh /home/jio/fcsrl_src/results
/home/jio/fcsrl_src/.venv-skl191/bin/python Yoo/experiments/e473/verify.py /home/jio/fcsrl_src/results
~~~
