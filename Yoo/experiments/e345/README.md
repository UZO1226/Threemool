# Park 차단 후 실제 공급 변화량을 누적해 조정하는 제어

e324의 조정 날짜와 3시간 창을 고정하고, 현재 상태에서 Park를 거친 기본 공급과 조정 공급의 차이를 절반으로 누적한다. 매 15분 실제 계량한 공급량과 목표의 오차에 따라 다음 기본 명령 또는 조정 명령을 선택한다. 같은 두 명령을 단순히 번갈아 쓰는 두 방법, 요청 배율 자체를 중간값으로 완화하는 방법과 비교한다. 3시간 뒤에는 FCSRL과 Park로 복귀해 다음 날 06:12까지 운전한다. [사전 설계](REFERENCES_AND_DESIGN.md), [누적 제어 및 경로 검산](meter.py)

시드 10 적합에서 차단 전 원래 조정 명령만 고르는 조건과 기본 명령만 고르는 조건 모두 원본 및 재적합 공정 각각 60개 경로의 120전이에서 e325의 공급량과 수질이 일치했다. [기준 운전 독립 검산](verify_anchors.py)

원자료는 /home/jio/fcsrl_src/results/e345_metered_pulse 아래에 있다. 각 파일에 기준 및 조정 후보의 차단 후 공급, 실제 공급, 누적 오차와 30시간 전체 경로가 있다. 다음 명령으로 다섯 시드의 적합과 확인을 재생한 뒤 결과를 집계한다. [집계 코드](report.py)

```bash
bash Yoo/experiments/e345/run.sh /home/jio/fcsrl_src/results
/home/jio/fcsrl_src/.venv-skl191/bin/python Yoo/experiments/e345/report.py /home/jio/fcsrl_src/results
```
