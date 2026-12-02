# 무개입 FCSRL 제안을 재사용할 때 전후반 조정의 상호작용

e344의 무개입, 전반 단독, 후반 단독, 양 구간 경로와 같은 조건에서 3시간 이후의 FCSRL 제안을 무개입 모의 운전의 값으로 고정한다. Park는 각 경로에서 실제 상태와 직전 공급을 계속 관측하므로 개입 이후의 최종 공급이 서로 달라질 수 있다. 이 진단은 해당 날짜 무개입 경로의 미래를 사용한다. [사전 설계](REFERENCES_AND_DESIGN.md), [제안 고정 및 경로 검산](fixed_actor.py)

원자료는 /home/jio/fcsrl_src/results/e346_fixed_actor 아래에 저장한다. 파일별 이전 구간은 e344 운전과 비교하며, 무개입 정책의 행동 좌표를 유량으로 복원했을 때 e333 기록과 매 시점 일치하는지 검사한다. [효과 집계](report.py)

```bash
bash Yoo/experiments/e346/run.sh /home/jio/fcsrl_src/results
/home/jio/fcsrl_src/.venv-skl191/bin/python Yoo/experiments/e346/report.py /home/jio/fcsrl_src/results
```
