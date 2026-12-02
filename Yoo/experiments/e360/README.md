# 새 DO 초과 직전의 보정을 되돌린 모의 운전

각 경로에서 e358만 최대 DO가 2를 넘은 첫 전이를 고른다. 그 전이를 포함해 1회, 4회, 12회의 PI 보정을 일시 해제하거나 3시간 종료 후부터 그때까지의 모든 보정을 해제한다. 모든 경우 FCSRL과 Park는 해당 상태에 반응하고, 선택한 구간이 끝나면 PI도 재개한다. 표적 전이의 초과 제거, 다른 시각의 초과, 익일까지의 총 수질과 공급을 구분해 집계한다. [설계](REFERENCES_AND_DESIGN.md), [원시 경로 분기](rollback.py), [물리 지표 집계](report.py)

```bash
bash Yoo/experiments/e360/run.sh /home/jio/fcsrl_src/results
/home/jio/fcsrl_src/.venv-skl191/bin/python Yoo/experiments/e360/report.py /home/jio/fcsrl_src/results
```
