# DO 상한을 사용한 NH4 회복 제어

e358의 NH4 직접 제어와 DO 상한 중 낮은 요청을 선택한다. 상한을 항상 허용하는 제어와 DO가 2 mg/L에 도달했거나 같은 추세로 다음 15분 안에 도달할 때만 허용하는 제어를 비교한다. 두 방식은 e325와 같은 첫 3시간을 실행한다. [사전 설계와 출처](REFERENCES_AND_DESIGN.md), [유량 제어와 검산](override.py), [결과 계산](report.py)

```bash
bash Yoo/experiments/e362/run.sh /home/jio/fcsrl_src/results
/home/jio/fcsrl_src/.venv-skl191/bin/python Yoo/experiments/e362/report.py /home/jio/fcsrl_src/results
```
