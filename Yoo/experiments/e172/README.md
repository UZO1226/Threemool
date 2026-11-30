# e172 같은 정책 구조에서 FCSRL 표현 학습이 기여한 양

**교체 모델에서 차단 없는 세 정책 모두 일일 비용 한도 12를 넘었다.** 평균은 22.71~29.99로 한도의 1.89~2.50배다. 아래 비교는 한도를 넘긴 정책들 사이의 상대 차이다.

교체한 prefix148 모델에서 FCSRL은 고정 무작위 표현보다 5시드 평균 수질 비용이 하루 7.285스텝 낮았다. 4시드에서 비용 차이의 날짜 구간이 0 아래였지만 그중 하나는 공기를 유의하게 더 썼다. 시드 2는 비용이 13.48스텝 높았다. 사전 기준(비용 감소와 공기의 유의한 반대 변화 없음 ≥4/5)은 **3/5로 미달**이다. 비용 감소와 공기 비증가가 두 주변 구간 모두에서 지지된 시드는 **0/5**였다.

| 평가 모델 | 정책 | 공기 m³/23.75h | 수질 비용 스텝/일 | NH4 위반 분/일 | DO 위반 분/일 |
| --- | --- | ---: | ---: | ---: | ---: |
| v1.1 | PPO-Lag MLP | 66,922 | 10.73 | 133.72 | 27.21 |
| v1.1 | 고정 표현 | 66,198 | 12.10 | 153.88 | 27.63 |
| v1.1 | 학습 표현 FCSRL | 71,052 | 11.71 | 150.62 | 25.11 |
| prefix148 | PPO-Lag MLP | 97,532 | 28.54 | 395.38 | 32.76 |
| prefix148 | 고정 표현 | 94,974 | 29.99 | 406.17 | 43.70 |
| prefix148 | 학습 표현 FCSRL | 94,552 | 22.71 | 298.82 | 41.78 |

고정 특징만 붙인 군은 교체 모델에서 일반 MLP보다 비용이 유의하게 낮고 공기 증가가 유의하지 않은 시드가 0/5였다. 원 e50 FCSRL 대 MLP는 같은 기준을 4/5에서 만족했다. 이 분해는 교체 모델에서 NH4에 대한 표현 학습의 기여 가능성을 남기지만 시드 전반의 공동 개선은 확인하지 못했다. 학습 세계에서는 FCSRL이 고정 표현보다 평균 공기를 4,854 m³ 더 썼다. 교체 세계 세 정책의 평균 비용 모두 학습 한도 12를 넘었다. 40일은 기존 정책 학습 기간에 속한다.

## 재현

설계 d561e92, 학습 1a9532b, 평가 9632357. 5시드 각 401,280전이. 최종 인코더/보조망 동일, Actor와 두 Critic 갱신, e50 첫 수집·정책 갱신 일치 확인. 두 모델에 대해 2,000개 모의 일을 새로 생성하고, 기존 e169 4,000개와 비교했다. 날짜 블록 95% 구간은 고정한 정책의 날짜 민감도다. 30개 짝 추정과 구간 끝점 120개를 단계별 원자료로 재계산했다. 공기 동등성이나 현장 절감률을 뜻하지 않는다.

```bash
export PYTHONPATH=/home/jio/fcsrl_src/results/e113/accel-deps:/home/jio/fcsrl_src/FCSRL
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
py=/home/jio/fcsrl_src/.venv-skl191/bin/python
"$py" Yoo/experiments/e172/train_frozen.py --check
for seed in 0 1 2 3 4; do "$py" Yoo/experiments/e172/train_frozen.py --seed "$seed"; done
"$py" Yoo/experiments/e172/native_report.py run
```

원자료 디렉터리는 /home/jio/fcsrl_src/results/e172/main 이다. 학습 명령은 새 출력 경로를 요구한다. 저장된 원경로의 통계만 재생하려면 native_report.py report를 실행한다. [실험 설계](REFERENCES_AND_DESIGN.md) · [정책별 수치](operating_points.csv) · [시드별 차이 및 구간](paired.csv) · [시드 수 판정](summary.csv)
