# e260 고정 제어기의 날짜 이동 및 공정 모델 교차 평가

배율 0.9와 1.0을 같은 날, 같은 시드와 구성원에 적용해 하루 공기와 두 수질의 차이를 구한다. 제어기 묶음은 FCSRL Actor와 Park 차단이고, 공정은 명령을 받아 다음 상태를 만들어 내는 평가 모델이다. 앞 기간의 제어기와 평가 모델을 그대로 쓴 뒤 기간 결과는 날짜 이동을 보여준다. 뒤 기간의 같은 날짜에서 제어기와 평가 모델을 따로 바꾸면 두 종류의 갱신 효과와 상호작용도 분리할 수 있다. 원본 및 재적합 식별자의 같은 번호 구성원은 서로 다른 적합 모델이다. [판정 기준과 평가 범위](REFERENCES_AND_DESIGN.md)

108일 제어기와 공정 모델을 동결해도 뒤 기간에는 5개 시드 모두 공동 기준을 놓쳤다. 앞 기간에 두 공정 모델에서 동시에 통과한 시드는 1/5였다. 뒤 기간에는 제어기와 공정 모델을 어느 조합으로 갱신해도 두 모델에서 동시에 통과한 시드가 0/5였다. 표는 5개 시드의 평균이다. 절감률은 시드별 원배율 운전 대비 백분율이고 양수일수록 공기를 덜 썼다. 위반 시간은 0.9 운전에서 원배율 운전을 뺀 분/일이다.

| 기간 | 제어기/공정 학습일 | 공기 절감 원본/재적합 (%) | NH₄ 위반 차이 원본/재적합 (분/일) | DO 위반 차이 원본/재적합 (분/일) |
|---|---|---:|---:|---:|
| 앞 | 108/108 | 1.33 / 3.93 | +1.80 / +0.39 | −0.09 / −2.22 |
| 뒤 | 108/108 | 0.59 / 0.69 | +7.74 / +3.27 | −0.27 / −0.84 |
| 뒤 | 148/108 | 2.51 / 2.88 | +14.28 / +0.84 | +0.15 / +0.39 |
| 뒤 | 108/148 | −0.58 / 0.33 | +6.93 / +9.15 | −0.45 / +3.96 |
| 뒤 | 148/148 | 0.90 / 1.59 | +5.40 / +11.28 | −0.39 / +5.10 |

날짜만 바꿔도 감량에 따른 NH₄ 위반 시간 차이가 원본에서 하루 5.94분, 재적합에서 2.88분 커졌다. 뒤 기간에 108일 공정을 유지하고 제어기만 갱신하면 배율 감량의 절감량은 각각 하루 1,555 및 1,784 m³ 늘었으나 NH₄ 위반 차이는 +6.54분과 −2.43분으로 방향이 갈렸다. 두 갱신의 NH₄ 상호작용도 −8.07분과 +4.56분이었다. 따라서 감량의 수질 비용을 해석할 때는 평가 날짜와 모델 선택을 함께 밝혀야 한다. [시드별 측정](metrics.csv) · [차이 분해](components.csv) · [사전 기준 판정](verdict.csv)

## 자료 및 재현

설계 8e83076, 폐루프 운전 bf47bdf, 집계 d81ff04. e260_cross는 서버 /home/jio/fcsrl_src/results 아래에 있다. 입력 e139의 68개 체크포인트 및 준비 자료를 원래 보관된 해시와 대조했다. 그 목록 E139_INPUT_SHA256SUMS의 SHA256은 4d741e592e331eae8a6620b251c68fb2f8a2542d33a273715cb3e48332643679, e198 재적합 두 모델과 e201 원본 목록을 기록한 OTHER_INPUT_SHA256SUMS의 SHA256은 37b8c83aef2c60b7cc39ed0c79a982e217221fd7cafdd5c550dc6573163730cd이다. 두 40일 구간의 7,600개 전이 모두 현장 기록의 구역별 공기 비율을 사용했다. 총량 부족으로 학습기별 기본 배분을 대신 쓴 전이는 0개였다.

아래 명령은 연구실 서버에서 원자료를 읽고 새 경로에 결과를 재생한다. 첫 6스텝을 원본과 재적합에서 e201의 기록과 맞춘 뒤 미보관 조건 30개를 운전한다. 각 조건은 40일, 다섯 구성원, 배율 두 가지다. 운영 기준은 각 기간 뒤 20일을 사용한다. 검산기는 같은 제어기의 첫 제안, 0.9 대 1.0의 첫 실행 전 배율, 날짜와 구성원 배열, 원 단계별 기록의 적분을 별도로 확인한다.

~~~bash
set -eu
src=/home/jio/fcsrl_src/results
root=$(mktemp -d)
for name in e201 e139; do ln -s "$src/$name" "$root/$name"; done
out="$root/e260_cross"
py=/home/jio/fcsrl_src/.venv-skl191/bin/python
exp=Yoo/experiments/e260
export PYTHONPATH="$src/e113/accel-deps:/home/jio/fcsrl_src/FCSRL"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
for world in raw refit; do "$py" "$exp/cross.py" "$out" 148 148 10 "$world" --probe; done
for seed in 10 11 12 13 14; do
    for controller in 108 148; do
        for plant in 108 148; do
            if [ "$controller" = 148 ] && [ "$plant" = 148 ]; then continue; fi
            for world in raw refit; do "$py" "$exp/cross.py" "$out" "$controller" "$plant" "$seed" "$world"; done
        done
    done
done
"$py" "$exp/decompose.py" "$root" "$out"
"$py" "$exp/verify.py" "$root"
~~~
