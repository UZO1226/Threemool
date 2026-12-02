# PI 회복 제어에서 다음 15분 수질을 확인한 뒤 보정한 운전

e358이 제안한 변경과 기존 FCSRL 공급이 모두 Park를 통과하고 서로 다른 유량을 낼 때, 같은 상태에서 다음 전이의 NH4와 최대 DO를 비교한다. 온라인 제어는 고정된 관측기의 예측을 쓴다. 별도 참고 제어는 두 물리 분기의 실제 한 단계 수질을 알고 결정한다. 첫 거부 전까지는 e358과의 경로 일치를 검산하며 실제 선택한 후보의 다음 수질을 단계마다 대조한다. [설계](REFERENCES_AND_DESIGN.md), [운전 및 검사](quality.py), [기간별 집계](report.py)

```bash
bash Yoo/experiments/e359/run.sh /home/jio/fcsrl_src/results
/home/jio/fcsrl_src/.venv-skl191/bin/python Yoo/experiments/e359/report.py /home/jio/fcsrl_src/results
```
