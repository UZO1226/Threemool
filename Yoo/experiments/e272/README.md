# e272 개별 폭기 명령의 결과를 이용한 FCSRL 출력층 갱신

원 Actor의 각 폭기 제안에 작은 정규 잡음을 더한 뒤 기존 Park 차단을 거쳐 운전한다. 같은 날짜와 구성원에서 각 명령 이후에 쓴 공기와 NH4 및 DO 위반 시간을 따로 집계해 정책 기울기를 구한다. 같은 자료에서 출력층의 65개 좌표 전체, 편향과 두 주성분만 사용한 갱신, 공기 단독 갱신을 비교한다. [근거와 사전 기준](REFERENCES_AND_DESIGN.md)

합성 이차 비용의 해석 기울기, 영 잡음 기준의 에피소드별 공기와 수질, 반대 탐색 잡음이 각각 자기 상태 경로를 따라가는 동작을 점검했다. 시드 10 원본 공정 첫 탐색 쌍에서 네 경로의 95개 제안과 세 비용 기울기를 보관된 관측에서 다시 계산했다. [원자료 검산](check_samples.py)

다섯 시드 및 두 모의 공정에서 무잡음과 네 탐색 쌍의 각 폭기량을 원래 scikit-learn 공정 모델에 넣어 다시 운전했다. 전체 51만 3천 전이의 행동 직전 관측 11개와 다음 시점 공기 및 두 위반 시간 모두 저장값과 일치했다. 각 하루 끝의 95번째 수질까지 확인했다. [재생 코드](replay_costs.py), [50개 경로 파일 체크섬과 전이 수](replay_costs.csv), [자료·공정 모델·원래 정책 체크섬](inputs.sha256)

## 다섯 시드 결과

두 후속 기간·두 공정의 공동 기준을 통과한 시드는 세 방법 모두 0/5였다. 전체 출력층의 수질 제약 갱신이 예측한 공기 절감은 22.22~47.18%였으나 별도로 둔 과거 확인 12일에서 채택된 것은 시드 11뿐이었다. 시드 11은 확인일의 원본과 재적합에서 각각 2.39%, 9.55% 절감했지만 9월에는 공기를 각각 3.10%, 2.08% 더 썼고 10~11월에도 각각 3.36%, 4.51% 더 썼다.

| 방법 | 과거 채택 | 후속 개별 통과 | 평균 공기 절감 | NH4 변화(분/일) | DO 변화(분/일) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 전체 출력층·두 수질 제약 | 1/5 | 0/20 | −0.652% | −0.840 | +0.150 |
| 세 좌표·두 수질 제약 | 0/5 | 0/20 | 0.000% | 0.000 | 0.000 |
| 전체 출력층·공기 단독 | 4/5 | 3/20 | −1.004% | −1.793 | −1.110 |

공기 단독군의 시드 12는 9월 두 공정에서 공기를 3.001%, 0.633% 줄이고 두 위반 시간도 줄였다. 10~11월에는 공기를 각각 0.865%, 2.289% 더 썼다. 표의 평균은 시드·기간·공정의 20개 조건을 동등하게 가중했다. [전체 운전 성적](metrics.csv) · [채택 크기](selection.csv) · [시드별 판정](verdict.csv)

## 재현

사전 설계 e21e8bb, 표본 수집 dc51c83, 학습 및 평가 a899ebc. 같은 출력 폴더를 사용하면 완결된 경로를 재사용한다. 모의 운전 중 탐색 자료는 에피소드별로, 최종 비교는 날짜와 구성원을 짝지어 보관한다.

~~~bash
out=/home/jio/fcsrl_src/results/e272_actor_gradient
bash Yoo/experiments/e272/collect.sh "$out"
bash Yoo/experiments/e272/run.sh "$out"
repo="$PWD"
(cd /home/jio/fcsrl_src/results && sha256sum --quiet -c "$repo/Yoo/experiments/e272/inputs.sha256")
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
/home/jio/fcsrl_src/.venv-skl191/bin/python Yoo/experiments/e272/replay_costs.py /home/jio/fcsrl_src/results "$out"
cmp "$out/replay_costs.csv" Yoo/experiments/e272/replay_costs.csv
~~~

서버 결과 폴더 SHA256SUMS에 전체 경로, 출력층, 집계표 및 로그의 체크섬을 기록했다. [서버 목록의 체크섬](archive.sha256)
