# 같은 NH4 상태에서 두 기준 유량으로 요청한 증량

e350 주방법에서 매 15분 실제로 방문한 회복 상태를 재생한다. FCSRL 제안 유량에 5%를 더한 후보와, 같은 상태의 Park 통과 기본 유량에 5%를 더해 다시 Park에 넣은 후보를 비교한다. 실제 다음 상태에는 e350의 명령만 공급한다. 두 후보는 원 정책과 같은 자료형의 행동 좌표로 차단기에 입력한다. 첫 재생 검산에서 후보의 변환 정밀도 차이를 발견해 두 후보의 자료형을 맞췄고, 수정 전 파일을 본 집계에서 제외했다. [사전 설계](REFERENCES_AND_DESIGN.md), [후보 평가 및 전 경로 일치 검사](authority.py)

원자료는 /home/jio/fcsrl_src/results/e351_recovery_authority 아래의 시드별 폴더에 저장한다. 이후 NH4 초과 시점과 직전 45분에 같은 조합을 집계한다. [상한, DO 및 실제 행동 여유 집계](report.py)

```bash
bash Yoo/experiments/e351/run.sh /home/jio/fcsrl_src/results
/home/jio/fcsrl_src/.venv-skl191/bin/python Yoo/experiments/e351/report.py /home/jio/fcsrl_src/results
```
