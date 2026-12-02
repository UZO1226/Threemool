# 회복 PI를 90분만 실행하고 FCSRL과 Park로 복귀하는 운전

e368과 같은 경로에서 같은 시각에 PI를 켜고 여섯 전이 뒤 권한을 기본 제어로 돌린다. 처음 90분 결과가 같은지, 해제한 뒤 상태마다 기본 제어기가 계산한 유량이 실제로 공급되는지 확인한다. [설계](REFERENCES_AND_DESIGN.md), [제한 시간 운전](timed.py), [작동 길이 및 사후 공급 변화](report.py)

```bash
bash Yoo/experiments/e369/run.sh /home/jio/fcsrl_src/results
OPENBLAS_NUM_THREADS=1 /home/jio/fcsrl_src/.venv-skl191/bin/python Yoo/experiments/e369/report.py /home/jio/fcsrl_src/results
```
