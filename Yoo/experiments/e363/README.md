# 초기 조정을 생략하고 같은 시각부터 NH4 피드백을 켠 운전

기존 선택 달력과 시각을 유지하고 원래 3시간 조정의 종료 시각부터 e358 양방향 NH4 제어를 적용한다. 첫 3시간은 무개입 FCSRL과 Park를 그대로 쓴다. 무개입, 초기 조정 단독 및 두 제어를 함께 적용한 경로와 비교한다. [근거와 설계](REFERENCES_AND_DESIGN.md), [회복 단독 운전](recovery_only.py), [전체 대조 계산](report.py)

```bash
bash Yoo/experiments/e363/run.sh /home/jio/fcsrl_src/results
/home/jio/fcsrl_src/.venv-skl191/bin/python Yoo/experiments/e363/report.py /home/jio/fcsrl_src/results
```
