# 회복 시작 때 NH4 직접 제어를 켤지 정할 수 있는 상한

3시간 종료 직전까지 실제 공급과 수질이 같은 두 운전을 짝지어 그 이후 FCSRL과 Park를 계속 사용하거나 e358 양방향 제어를 추가한 결과를 비교한다. 초기 3시간 조정을 적용한 경우와 생략한 경우에 각각 가능한 최대 절감률을 계산한다. 같은 경로에는 당일과 익일에 같은 선택을 쓴다. [사전 설계와 선행 구현](REFERENCES_AND_DESIGN.md), [전체 계산과 검산](opportunity.py)

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /home/jio/fcsrl_src/.venv-skl191/bin/python Yoo/experiments/e364/opportunity.py /home/jio/fcsrl_src/results
```
