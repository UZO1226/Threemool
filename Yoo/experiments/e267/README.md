# e267 공정을 정확히 알려준 FCSRL 출력층 학습

공정 두 종류에 서로 다른 출력층을 허용해도 **모두에서 공기를 줄일 가능성이 남은 시드는 최대 1/5**였다. 4/5라는 사전 기준에 미달해 별도 확인일 운전과 두 개발 기간 운전은 시작하지 않았다. 따라서 1/5는 실제 통과 수가 아니다. [사전 설계와 문헌](REFERENCES_AND_DESIGN.md), [시드별 상한](fit_gate.csv)

학습 12일에서 원본 모델은 시드 10에서만 원 정책보다 공기를 줄이고 NH4와 DO 위반 시간을 늘리지 않는 축 후보를 골랐다. 재적합에서는 시드 10, 11, 12가 해당했다. 양쪽에서 후보가 남은 시드 10도 모델마다 선택이 달랐다. 원본은 출력 편향을 높이는 방향으로 공기 2.24%와 NH4·DO 위반 하루 12.00분·2.25분을 줄였다. 재적합은 두 번째 은닉 방향에서 공기 1.72%와 위반 4.25분·0.75분을 줄였다. [전체 학습 선택과 효과](fit.csv)

공통 후보를 고르는 e265와 달리 모의 모델의 정체를 알려줘도 원본에서는 네 시드가 원점이었다. 이 네 시드는 해당 공정에서 실행하는 정책이 원 정책과 같아 공기 절감률이 반드시 0%다. 이 결과가 제한하는 대상은 이 세 가중치 좌표의 여섯 후보 및 선택 규칙이다. 공정을 이력으로 식별하는 정확도는 측정하지 않았다.

## 재현

사전 결정 91e9d16, 구현 230a226. 독립 검산에서 공개된 e265의 후보별 수치를 다시 정렬해 열 개의 공정별 선택과 다섯 시드의 상한을 일치시켰다. 실행 코드는 각 후보의 12일·5개 구성원 결과를 먼저 e264 원자료에서 다시 집계한다.

~~~bash
r=/home/jio/fcsrl_src/results
py=/home/jio/fcsrl_src/.venv-skl191/bin/python
export PYTHONPATH="$r/e113/accel-deps:/home/jio/fcsrl_src/FCSRL"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
"$py" Yoo/experiments/e267/conditioned.py toy "$r/e264_head" "$r/e265_direct" "$r/e267_conditioned"
"$py" Yoo/experiments/e267/conditioned.py run "$r/e264_head" "$r/e265_direct" "$r/e267_conditioned"
~~~
