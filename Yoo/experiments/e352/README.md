# 기준 공급과 NH4 선행 길이를 바꾼 회복 제어

첫 3시간의 운전은 동일하다. 이후 NH4가 상승할 때 위험을 한 전이 또는 세 전이 앞서 판단하고, 증량 기준을 FCSRL 요청 또는 Park를 거친 기본 공급으로 정한다. 네 방법 모두 감량 가능한 양을 같은 상태에서 과거에 더 쓴 실제 공급 부피로 제한한다. [사전 설계](REFERENCES_AND_DESIGN.md), [온라인 운전](advance.py)

원자료는 /home/jio/fcsrl_src/results/e352_delivered_ammonia_lead 아래에 저장한다. 한 단계 및 FCSRL 제안 기준은 e350 주방법 경로를 재사용한다. 각 경로가 처음 달라질 시점을 e351에서 측정한 독립 후보로 검산한 뒤 익일까지의 물리 지표와 요인 차이를 집계한다. [집계 및 검산](report.py)

```bash
bash Yoo/experiments/e352/run.sh /home/jio/fcsrl_src/results
/home/jio/fcsrl_src/.venv-skl191/bin/python Yoo/experiments/e352/report.py /home/jio/fcsrl_src/results
```
