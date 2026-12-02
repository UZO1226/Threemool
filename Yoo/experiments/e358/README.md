# 3시간 뒤 NH4 피드백으로 FCSRL의 실제 공급을 양방향 보정

첫 3시간은 기존 FCSRL 조정을 그대로 운전한다. 이후 현재 NH4와 한 단계의 변화, 직전 실제 공급을 이용해 목표 유량을 계산한다. 새 명령도 Park에 통과시킨 뒤 원래 공급과 목표 사이에서 실제 유량이 최대 450 m³/h 변할 때만 선택한다. 양방향, 감량 단독, 증량 단독을 각각 익일까지 운전한다. [사전 설계](REFERENCES_AND_DESIGN.md), [제어 규칙과 독립 검산](feedback.py), [물리 지표 집계](report.py)

```bash
bash Yoo/experiments/e358/run.sh /home/jio/fcsrl_src/results
/home/jio/fcsrl_src/.venv-skl191/bin/python Yoo/experiments/e358/report.py /home/jio/fcsrl_src/results
```

원자료는 서버의 /home/jio/fcsrl_src/results/e358_bounded_ammonia_pi 아래에 저장한다.
