# 유입 암모늄 질량을 회복 PI의 시작·지속 결정에 사용한 결과

직전 90분의 공급 공기량을 그동안 유입된 암모늄 질량으로 나눈 값을 후보 변수로 더했다. 60개 주 제외 적합 중 3개에서 새 변수가 선택됐고, 확인에 적용한 다섯 규칙은 모두 기존 변수를 골랐다. 질량만 추가한 대조에서는 각각 16/60과 1/5였다. 각 유량 측정 시각 이전 또는 같은 시각에 기록된 유입 농도를 사용했다. [시점 및 부하 계산](load_control.py), [설계](REFERENCES_AND_DESIGN.md), [규칙](rules.csv)

새 비율을 허용하면 30시간 수질과 0.5% 절감이 6/20, 질량만 더하면 3/20이었다. e371은 6/20이었다. 두 방법 모두 양 모형·종료점을 동시에 적용하면 적합 0/5, 확인 1/5, 공동 0/5였다. 양 기간을 함께 보고 고른 사후 최적값도 다섯 시드 모두 e371과 같았다. 같은 과거 모의 제어의 세 물리 분기를 사용한 결과다. [물리 측정](metrics.csv), [시드별 판정](by_seed.csv), [사후 최적값](hindsight.csv)

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /home/jio/fcsrl_src/.venv-skl191/bin/python Yoo/experiments/e372/load_control.py /home/jio/fcsrl_src/results
```
