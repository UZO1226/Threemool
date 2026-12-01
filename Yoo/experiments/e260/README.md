# e260 고정 제어기의 날짜 이동 및 공정 모델 교차 평가

배율 0.9와 1.0을 같은 날, 같은 시드와 구성원에 적용해 하루 공기와 두 수질의 차이를 구한다. 제어기 묶음은 FCSRL Actor와 Park 차단이고, 공정은 명령을 받아 다음 상태를 만들어 내는 평가 모델이다. 앞 기간의 제어기와 평가 모델을 그대로 쓴 뒤 기간 결과는 날짜 이동을 보여준다. 뒤 기간의 같은 날짜에서 제어기와 평가 모델을 따로 바꾸면 두 종류의 갱신 효과와 상호작용도 분리할 수 있다. 원본 및 재적합 식별자의 같은 번호 구성원은 서로 다른 적합 모델이다. [판정 기준과 평가 범위](REFERENCES_AND_DESIGN.md)

현재 새 폐루프 경로를 계산 중이다. 시드별 판정과 요인별 크기는 전체 교차표가 채워진 뒤 기록한다.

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
