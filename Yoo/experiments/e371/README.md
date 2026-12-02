# 회복 PI를 시험할지와 90분 후에 계속할지를 순차적으로 결정

첫 결정은 FCSRL·Park의 유량과 회복 직전 센서를 사용한다. 실제로 PI를 켠 경로에서만 90분 뒤 NH4·최대 DO와 공급 반응을 읽고 지속 또는 해제를 결정한다. 적합 주 하나를 제외한 자료로 두 규칙을 함께 고르며, 확인 기간은 적합 전체에서 고른 정책으로 평가한다. [설계 및 정보 사용 시각](REFERENCES_AND_DESIGN.md), [순차 선택과 물리 제약 검산](sequential.py)

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /home/jio/fcsrl_src/.venv-skl191/bin/python Yoo/experiments/e371/sequential.py /home/jio/fcsrl_src/results
```
