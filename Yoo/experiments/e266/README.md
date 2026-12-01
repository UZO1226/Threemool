# e266 공기 명령 변경에 따른 수질 변화의 복원

같은 날 기준 명령과 대안 명령을 다른 모의 공정에서 실행한 결과를 정답으로 삼는다. 두 명령은 이미 기록된 유량열이다. 예측 쪽은 기준 운전에서 생긴 공정 모델의 잔차가 대안 운전에도 같다고 가정한다. 이 가정이 NH4 및 DO 위반 시간의 변화를 더 정확하게 추정하는지 검증한다. [사전 기준](REFERENCES_AND_DESIGN.md)

## 재현

설계 784c587, 구현 bba3cae. 합성 예제로, 제어 명령에 관계없이 작용하는 농도 외란은 재생할 수 있지만 공기 반응 기울기의 오류는 기준 경로를 정확히 맞춰도 남는 것을 확인했다. 실제 모의 비교의 날짜와 구성원 순서 및 정답 경로는 e201과 e260에 대조한다.

~~~bash
set -eu
root=/home/jio/fcsrl_src/results
exp=Yoo/experiments/e266
out="$root/e266_response"
py=/home/jio/fcsrl_src/.venv-skl191/bin/python
export PYTHONPATH="$root/e113/accel-deps:/home/jio/fcsrl_src/FCSRL"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
"$py" "$exp/quality_response.py" toy "$root" "$out"
"$py" "$exp/quality_response.py" probe "$root" "$out"
"$py" "$exp/quality_response.py" run "$root" "$out"
"$py" "$exp/quality_response.py" report "$root" "$out"
~~~
