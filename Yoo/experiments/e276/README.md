# e276 한 번의 폭기 명령이 이후 운전에 미친 영향으로 FCSRL 출력층 학습

같은 날과 같은 모의 공정 상태에서 출발해, 원 FCSRL의 폭기 명령을 한 번만 양쪽으로 바꾼다. 이후에는 두 경로에서 같은 기존 Actor와 Park 차단기가 자기 상태에 따라 작동한다. 15분·1시간·하루 끝까지 관찰한 공기와 두 위반 시간으로 각각 출력층을 학습한다. [사전 설계 및 판정 기준](REFERENCES_AND_DESIGN.md)

## 첫 번째 분기 검산

시드 10, 원본 공정에서 과거 12일과 5개 모델 구성원에 대해 운전일의 첫 24개 시점 중 하나를 골랐다. 60쌍 중 22쌍에서는 두 명령이 같은 공급 유량이 됐고, 이때 하루 끝까지 두 경로의 상태가 정확히 같았다. 나머지 38쌍 모두에서 분기 직후 공기량이 달랐다. 분기 후 누적 NH4 초과 시간이 서로 달라진 쌍은 15분에 0개, 한 시간에 1개, 하루 끝까지 3개였다. 최대 DO 초과 시간은 세 관찰 길이 모두 0쌍이었다. 이 수치는 명령 간 차이가 관찰된 빈도이며, 새 출력층으로 공기를 절감한 횟수는 후속 운전에서 집계한다.

두 경로의 공급 유량과 다음 상태로부터 에피소드별로 비용을 따로 합산해 먼저 뺀 학습 코드와 대조했다. 이와 별도로 무개입 경로 60개, 95시점의 요청·공급 유량·세 비용은 e272에서 저장한 값과 일치했다. 학습 파일을 저장한 뒤에는 동일한 검산 명령에 `--require-fit`을 주면 세 비용과 세 관찰 길이에 대한 65개 계수의 경사도 독립적으로 자동 미분해 대조한다. [경로 및 기울기 검산](check_pairs.py)

~~~bash
r=/home/jio/fcsrl_src/results
bash Yoo/experiments/e276/run.sh "$r/e272_actor_gradient" "$r/e276_single_deviation"
export PYTHONPATH="$r/e113/accel-deps:/home/jio/fcsrl_src/FCSRL"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
/home/jio/fcsrl_src/.venv-skl191/bin/python Yoo/experiments/e276/check_pairs.py "$r/e272_actor_gradient" "$r/e276_single_deviation" 10 --require-fit
~~~
