# 회복 구간에서 NH4로 DO 목표를 정하는 제어

현재 NH4의 절반을 0.5~2.0 mg/L로 제한해 목표 DO로 삼고 현재 최대 DO와의 차이로 공급을 조정한다. 3시간 뒤부터 같은 양방향 FCSRL 보정을 사용하면서 고정 DO 목표 1.6 및 e358의 직접 NH4 제어를 비교한다. [설계 및 선행 구현](REFERENCES_AND_DESIGN.md), [운전 및 목표 유량 재계산](cascade.py), [당일과 30시간 집계](report.py)

```bash
bash Yoo/experiments/e361/run.sh /home/jio/fcsrl_src/results
/home/jio/fcsrl_src/.venv-skl191/bin/python Yoo/experiments/e361/report.py /home/jio/fcsrl_src/results
```
