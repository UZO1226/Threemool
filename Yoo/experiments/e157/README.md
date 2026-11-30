# e157 FCSRL에서 위험 선택과 예측 차단을 합치면 공기를 아끼는가

## 무엇을 합쳤나

Yoo의 DARROW FCSRL이 폭기 명령을 낸다. Lee식 선택기는 원래 명령과 주변 네 후보의 한 시간 NH4 및 DO 위반률 합을 예측한다. 단순 직렬에서는 그 값이 가장 낮은 후보를 Park의 차단에 넘긴다. 감량 선택에서는 선택기가 원래 명령을 올리려 할 때 원 명령을 유지한다. 두 경우 모두 마지막에는 동일한 Park 차단이 공기를 올리거나 내릴 수 있다. 매번 실제로 실행된 명령이 다음 공정 상태에 반영된다. 감량 선택이 에피소드 전체에서 절감을 보장하지는 않는다.

세 방법을 모두 쓴 조건은 Yoo의 학습 중 Actor 출력 보정까지 적용한 e50 정책으로 출발한다. 기본과 보정 정책은 같은 시드에서 별도로 학습한 체크포인트다. 두 정책 모두 e155에서 적합한 동일 시드의 선택기와 같은 v1.1 차단 모델을 사용했다. 실행 중 재학습은 없다.

| 이 기록의 이름 | 고정 정책 | 위험 선택 | 최종 차단 |
| --- | --- | --- | --- |
| none | 기본 FCSRL | 없음 | 없음 |
| risk | 기본 FCSRL | 원 후보 5개 | 없음 |
| shield | 기본 FCSRL | 없음 | Park |
| serial | 기본 FCSRL | 원 후보 5개 | Park |
| cut_only | 기본 FCSRL | 선택기가 증량을 택하면 원 명령 유지 | Park |
| actor_shield | 출력 보정 FCSRL | 없음 | Park |
| actor_cut_only | 출력 보정 FCSRL | 선택기가 증량을 택하면 원 명령 유지 | Park |

[실행 전 근거와 판정](REFERENCES_AND_DESIGN.md). 기본 비교를 e839669에서 고정했고, 기본 비교의 결과 파일이 아직 0개일 때 세 팀 결합에 대한 보조 비교를 074c75b에서 추가했다.

## 데이터와 지표

공통 DARROW e50 전처리의 Tilburg 운전 기록을 사용했다. e50 정책과 e155 위험 예측기를 그대로 불러왔다. 검증은 2021년 11월 10일부터 12월 19일까지 40일이다. v1.1과 앞 148일로 적합한 모델을 모두 쓰고, 각 날짜와 각 시드에서 대리 모델 구성원 다섯 개를 평가했다. 서로 다른 두 평가에서도 차단이 참조하는 모델은 v1.1이다. 평가는 과거에 사용한 날짜의 모의 운전이다.

공기 유량(m³/h)을 15분 간격으로 95번 적분해 23.75시간당 공기량을 구했다. 각 스텝에서 NH4가 4 mg N/L를 넘으면 NH4 위반, 세 구역 DO 중 최댓값이 2 mg/L를 넘으면 DO 위반이다. 하루 비용은 두 위반 횟수의 합이다. 같은 스텝에 둘 다 발생하면 2를 더한다. 표의 위반률은 전체 스텝 중 각 위반이 발생한 비율이다. 전력은 측정하지 않았다.

## 코드와 재현

Park/code/min_brake.py (9176b9b)를 이 폴더의 min_brake_park.py로 복사했다. Lee의 e55/e56 위험 회귀를 기존에 Yoo/e135/risk.py로 이식한 구현, Lee/e63의 다섯 후보를 이용한 Yoo/e155 RiskSelect, 동일한 모의 환경과 로그 수집기를 재사용한다. 예측 호출에는 e135와 같은 유한 숫자 트리 순회를 이용하고 원 sklearn 모델 및 e155 단독 조건의 기록으로 확인했다. 재실행에는 기존 e50, e139, e155의 모델과 체크포인트가 필요하다. 경로와 SHA-256은 실행 때 기록한다.

실행 환경은 CPU, Python 3.11 및 e50 전용 sklearn 가상환경이다. 저장소 최상위에서 실행한다.

```bash
export PYTHONPATH=/home/jio/fcsrl_src/results/e113/accel-deps:/home/jio/fcsrl_src
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
experiment=Yoo/experiments/e157
py=/home/jio/fcsrl_src/.venv-skl191/bin/python
"$py" "$experiment/evaluate.py" run
"$py" "$experiment/evaluate.py" actor --jobs 4
"$py" "$experiment/report.py"
```

새 스텝 기록과 해시는 /home/jio/fcsrl_src/results/e157/main, 기존 단독 조건은 /home/jio/fcsrl_src/results/e155/main에 있다.
