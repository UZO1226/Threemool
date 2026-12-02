# 첫 90분의 감량만 바꿀 수 있을 때의 공급 절감 여지

날짜와 시작 시각, 후반부의 폭기 계획이 같은 경로를 비교한다. 전반 감량 폭은 원래 값, 절반, 취소 중 하나다. 전반에 증량하도록 정한 날에는 원래대로 증량한다. 공통 날짜별 결정을 전수 열거하고 정수 최적화의 결과와 대조한다. 같은 날짜에서도 구성원과 모형마다 다른 결정을 할 수 있는 경우를 따로 측정한다. [설계와 근거](REFERENCES_AND_DESIGN.md), [경로 검증 및 최적화](strength.py)

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /home/jio/fcsrl_src/.venv-skl191/bin/python Yoo/experiments/e355/strength.py /home/jio/fcsrl_src/results
```
