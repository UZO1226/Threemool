# NH4 회복 제어를 켜기 전에 두 정책의 90분 반응을 예측

같은 관측 상태에서 무개입 FCSRL과 Park를 유지하는 경우와 NH4 직접 제어를 켜는 경우를 각각 여섯 전이 전개한다. 현재 유입과 구역 분배 비율을 고정하고 매번 예측된 수질로 다음 명령을 계산한다. 예상 공기량을 줄이고 수질을 지키는 경우에만 NH4 회복을 켜며, 이후 30시간 종료까지 선택한 제어를 유지한다. 실제 90분 결과를 사후 제공해 동일한 식으로 선택한 경우와 비교한다. [설계와 근거](REFERENCES_AND_DESIGN.md), [폐루프 예측 및 운전](project.py), [모형 오차와 장기 효과 집계](report.py)

```bash
bash Yoo/experiments/e368/run.sh /home/jio/fcsrl_src/results
OPENBLAS_NUM_THREADS=1 /home/jio/fcsrl_src/.venv-skl191/bin/python Yoo/experiments/e368/report.py /home/jio/fcsrl_src/results
```
