# e256 아침 센서에 따른 하루 운전 배율 선택

e255의 사후 상한을 실제 제어 시점으로 옮겨, 첫 개발 기간 최초 20일에서 네 초기 센서 중 하나의 문턱과 두 배율을 각 시드별로 골랐다. 이후 두 개발 기간 뒤 20일에서 사전 공동 기준을 통과한 시드는 0/5였다. 다섯 중 네 시드는 학습에서 원배율 유지가 선택됐다. 시드 13은 수온이 21.074°C 이하이면 0.9, 높으면 0.8을 골랐다. 앞 평가에서 두 모델 중 작은 절감률은 2.75%였지만 원 모델의 DO 위반이 하루 0.45분 늘었다. 뒤 평가에서 같은 규칙은 모든 날짜에 0.9를 선택해 고정 배율과 같아졌고 NH4 위반이 원본과 재적합에서 각각 하루 11.10분, 7.65분 늘었다.

음성 대조인 센서 날짜 순환 이동에서도 일부 시드는 공기를 절감했다. 초기 수질과 배율의 인과 관계를 이 결과로 추정하기 어렵다. 80일 첫 관측을 원 센서 TSV와 대조했고 60개 평가 셀의 세 종료 차이를 e201의 15분 유량과 수질에서 다시 계산했다. 다섯 시드의 전체 규칙과 시드별 판정은 rules.csv와 verdict.csv에 있다. e255와 같은 모의 경로, CPU 환경이다. 설계 1aac67c, 실행 06c87a7. 서버 저장 폴더는 /home/jio/fcsrl_src/results/e256_morning이다.

~~~bash
root=/home/jio/fcsrl_src/results
out=$(mktemp -d)
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /home/jio/fcsrl_src/.venv-skl191/bin/python Yoo/experiments/e256/morning.py "$root" "$out"
diff Yoo/experiments/e256/verdict.csv "$out/verdict.csv"
~~~
