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
