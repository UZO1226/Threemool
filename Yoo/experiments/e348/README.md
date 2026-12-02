# Park의 신규 증량 보정 직전 한 번의 공급 변화

e347에서 확인한 정상 FCSRL 운전의 첫 신규 보정 바로 전 15분에만 기본 요청을 5% 늘리거나 줄인다. 공정과 정책 상태를 재설정하지 않고 같은 FCSRL과 Park를 거쳐 다음 날 06:12까지 추적한다. 비교군은 같은 경로에서 그 한 번의 요청도 바꾸지 않은 e325 운전이다. 보정 시점을 미래에서 가져왔기 때문에 선제 공급의 물리적 가능성을 보는 시험이다. [사전 설계](REFERENCES_AND_DESIGN.md), [사건 선택 및 분기 검산](preempt.py)

운전 파일은 /home/jio/fcsrl_src/results/e348_preempt_recovery 아래에 저장한다. 분기 전 공급, 수질, 요청을 대조하고 선택되지 않은 경로가 끝까지 원래 운전과 일치하는지 검사한다. [종료점 및 사건별 집계](report.py)

```bash
bash Yoo/experiments/e348/run.sh /home/jio/fcsrl_src/results
/home/jio/fcsrl_src/.venv-skl191/bin/python Yoo/experiments/e348/report.py /home/jio/fcsrl_src/results
```
