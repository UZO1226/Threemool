# NH4에 따라 추가 공급하고 실제로 더 쓴 부피를 회수하는 FCSRL 제어

원래 3시간 조정 이후에는 매 15분 FCSRL이 현재 상태에서 제안하고 Park가 후보별 실제 공급을 정한다. NH4 수준과 한 전이 동안의 상승이 기준 초과를 가리키면서 최대 DO가 2 이하이면 5% 증량을 제안한다. NH4가 4 미만이고 직전보다 낮아지면 5% 감량을 제안하되 주방법은 해당 경로에서 앞서 실제로 더 쓴 부피까지만 회수한다. 원래 운전, 위험 증량만 허용한 운전, 회수 한도 없이 감량하는 운전을 대조한다. [사전 설계 및 선행 연구](REFERENCES_AND_DESIGN.md), [제어 규칙 및 실측 검산](recovery.py)

보정 사건 시각은 제어기에 입력하지 않는다. 결과 분석에서만 e348의 사건 존재 여부로 나누어 기존 NH4 손실이 남던 경로가 개선되는지 확인한다. 원자료는 /home/jio/fcsrl_src/results/e350_ammonia_recovery 아래에 저장한다. [종료점 및 하위 집단의 기간 평균 기여](report.py)

```bash
bash Yoo/experiments/e350/run.sh /home/jio/fcsrl_src/results
/home/jio/fcsrl_src/.venv-skl191/bin/python Yoo/experiments/e350/report.py /home/jio/fcsrl_src/results
```
