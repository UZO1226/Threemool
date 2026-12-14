# e1375 같은 공기 예산에서의 차단과 학습 정책

2021년 8월 21일까지 적합한 prefix108 모의 공정과 FCSRL 체크포인트를 사용한다. Park의 피드백 제어기와 실행 차단을 대조군으로 두고, Lee의 두 운전점 선택 및 실제 에피소드 배정 함수를 같은 제어 환경에 적용한다. 공기 보정 12일과 시간상 뒤인 평가 17일을 분리한다. 한도 밖의 공기량과 실패한 시드도 모두 보고한다. [동결한 설계와 근거](REFERENCES_AND_DESIGN.md)

기존 e139의 실행 환경에서 아래 순서로 재현한다. E1375_OUT은 새 폴더 경로로 지정한다. 교정 결과는 air_lock.json에 보관한다. 실행은 날짜, 모델 구성원, 시드, 제어기별 공기량과 농도 경로를 남기고, 평가 프로그램은 혼합 운전 결과를 별도 끝점 경로로 검산한다.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
export PYTHONPATH=/home/jio/fcsrl_src/results/e113/accel-deps
export E1375_OUT="$(mktemp -d)/output"
py=/home/jio/fcsrl_src/.venv-skl191/bin/python
"$py" run.py --smoke
"$py" run.py --workers 3
"$py" report.py "$E1375_OUT"
```

공유 실행 결과 폴더는 /home/jio/fcsrl_src/results/e1375이고 심사 기록은 /home/jio/fcsrl_src/results/yoo-fcsrl-review-loop/round-0375이다. 실행 후 verdict.json에서 주 판정과 공기 기준을 통과한 시드 수를 확인할 수 있다. controller_differences.csv는 최근접 한 점, 기본 명령과 실제 혼합을 구분하며, intervals.csv는 두 주 대조의 날짜 블록 구간을 기록한다.

## 실행 결과

8월 26일부터 9월 6일까지의 12일에서 다섯 FCSRL 정책 모두 목표 공기량을 사이에 두는 두 운전점을 찾았다. 고정한 배정을 뒤의 17일에서 실행하자 같은 차단을 쓴 피드백 제어기 대비 공기량 차이가 시드 10부터 14까지 각각 +4.946%, −1.581%, −0.150%, −4.440%, −3.177%였다. 1% 허용치를 만족한 시드는 하나로, 동일 공기량에서 학습 정책의 우위를 판정할 수 없었다. 피드백 제어기끼리 비교하면 차단을 켰을 때 NH4 위반률은 0.743%p 낮아졌고 DO 위반률은 0.037%p 높아졌다. 날짜 블록 95% 구간은 각각 [−1.474, −0.062]와 [−0.297, +0.409]였다.

설계 커밋은 a649f9f3, 실행 커밋은 bc545f12다. 원 실행은 경로와 세 CSV를 작성한 다음 NumPy 정수의 JSON 저장 단계에서 종료됐다. 정수 집계 자료형을 바로잡고 저장된 궤적으로 보고서만 재생했다. 세 CSV는 원 실행의 파일과 바이트 단위로 일치했다. 혼합 운전의 공기, 수질과 차단 개입을 별도 실행한 두 끝점 궤적에 대조했다. [시드별 차이](controller_differences.csv), [날짜별 차이](paired_daily.csv), [날짜 블록 구간](intervals.csv), [사전 기준에 따른 판정](verdict.json)에 검산 결과를 남겼다.
