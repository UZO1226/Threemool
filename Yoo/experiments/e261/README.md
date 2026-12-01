# e261 아침 관측 조건별 감량 비율

시드별로 각 아침 상태에서 하루 배율을 0.9로 택할 확률을 학습했다. 처음 20일의 원 경로에서 학습한 뒤 규칙을 고정했다. 시드 13에서는 모든 날에 0.9, 나머지 네 시드에서는 모든 날에 1.0을 적용한다. 같은 시드의 고정 대조, 결정적 문턱 대조, 조건부 확률 정책의 최종 행동이 완전히 같다. 따라서 이 조건부 정책이 같은 시드의 두 대조를 0.5%p 이상 앞설 가능성은 이미 배제된다. 각 정책이 달성한 절대 절감률과 수질 위반 분은 e260의 전체 자료를 확보한 뒤 별도로 집계한다. [실행 전 판정](REFERENCES_AND_DESIGN.md), [고정 정책](rules.csv)

확률 최적화에는 두 수질의 개별 제약과 원본 및 재적합 양쪽에서 작게 추정되는 절감률을 사용했다. HiGHS 해를 원래 15분 궤적과 독립적인 평면 도형 계산으로 검산했다. 가능한 좌우 감량 비율을 좌표로 두고, 수질 제약 경계와 두 모델의 절감률이 같아지는 직선, 범위 경계의 교점에서 목적을 다시 계산했다. 다섯 시드와 세 방법의 학습 최적값 15개가 모두 재현됐다. 실제 선택된 비율은 0 또는 1이므로 같은 날 난수를 바꾸어도 선택 결과는 동일하다.

## 재현

설계 4a02167, 실행 9ebd767, 원자료 최적값 검산 5e41a7f. e255의 날짜별 값과 e260의 뒤 기간 원 경로, e256과 동일한 첫 센서값을 사용한다. 저장 위치는 연구실 서버 /home/jio/fcsrl_src/results/e261_fraction이다. 아래 명령은 자체 출력 폴더에서 재현한다.

~~~bash
set -eu
root=/home/jio/fcsrl_src/results
tmp=$(mktemp -d)
for name in e201 e139 e255_portfolio e260_cross; do ln -s "$root/$name" "$tmp/$name"; done
py=/home/jio/fcsrl_src/.venv-skl191/bin/python
exp=Yoo/experiments/e261
raw=/home/jio/사물/Yoo/data/dynamic-modeling-of-wastewater-treatment-process/train_val_test_online_dataset.csv
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
"$py" "$exp/fraction.py" fit "$tmp" "$tmp/e261_fraction"
diff "$exp/rules.csv" "$tmp/e261_fraction/rules.csv"
"$py" "$exp/verify_fit.py" "$tmp" "$raw"
"$py" "$exp/fraction.py" evaluate "$tmp" "$tmp/e261_fraction"
~~~
