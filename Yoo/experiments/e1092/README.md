# e1092 세 범주와 FCSRL 표현 학습

세 범주를 준 고정 표현의 네 운전 기준 통과는 뒤 27일 12/16, 개발 원본 12/16이었다. 같은 범주에서 표현까지 학습하면 각각 12/16과 12/16이었다. 사전 기준은 양성 대조 충족, 입력 단순화 미달, 표현 학습의 추가 이득 미달이었다.

| 구간 | 입력 | 표현 | 공기 절감 % | 평균 NH4 차이 mg N/L | NH4 초과 시간 차이 분/일 | DO 초과 시간 차이 분/일 | 네 기준 |
|---|---|---|---:|---:|---:|---:|---:|
| dev_raw | coarse | frozen | 2.41 | +0.112 | -0.39 | -1.27 | 12/16 |
| dev_raw | coarse | full | 2.20 | +0.061 | -0.67 | -1.20 | 12/16 |
| dev_raw | sensors | frozen | 2.01 | +0.179 | -0.24 | +0.12 | 0/16 |
| dev_raw | sensors | full | 2.13 | +0.188 | +0.05 | +0.32 | 0/16 |
| dev_refit | coarse | frozen | 3.02 | +0.091 | +0.35 | -0.95 | 12/16 |
| dev_refit | coarse | full | 2.87 | +0.040 | -0.42 | -1.09 | 12/16 |
| dev_refit | sensors | frozen | 2.47 | +0.148 | +0.50 | +0.67 | 2/16 |
| dev_refit | sensors | full | 2.99 | +0.133 | +0.09 | +0.46 | 1/16 |
| held | coarse | frozen | 4.00 | +0.001 | +2.08 | -4.18 | 12/16 |
| held | coarse | full | 3.45 | -0.030 | +1.70 | -2.83 | 12/16 |
| held | sensors | frozen | 4.09 | -0.006 | +1.09 | -1.22 | 9/16 |
| held | sensors | full | 3.82 | -0.019 | +0.81 | -4.01 | 13/16 |

coarse는 세 운전 범주, sensors는 13개 공정 관측이다. frozen은 인코더 고정, full은 동역학 및 가능성 손실로 인코더를 갱신했다. 두 입력 모두 정책망의 크기는 같다. 수질 차이는 같은 날 중립 운전 대비 값이다. 허용 범위 안에서 초과 시간이 늘어도 네 기준을 통과할 수 있다.

실행 시점에 시드별 세 범주의 최빈 행동을 읽어 동일한 결정 규칙으로 재생했다. 표의 결과는 여러 번 사용한 DARROW 모의 환경에서의 성과이며, 실제 처리장이나 다른 자료에서의 일반화는 검증 범위 밖이다. 구간은 같은 날짜 위의 시드 변동을 나타낸다.

## 재현

32개 정책 학습 커밋 ff699f35e8912f674825a1d510bfcca0fa3648c0, 평가 커밋 3511caa1209a8f01e1d1dc307e1026b62f7e9dbd. 앞 81일 4멤버, 16개 시드, 시드당 240회 갱신, 회당 32일과 7개 결정. 마지막 240회의 최빈 운전을 뒤 27일, 개발 원본 및 재적합 34일에서 5멤버와 8개 교란으로 평가했다. 시드별 실제 표집 인덱스는 complete.npz에 있다.

같은 소스 캐시와 가상환경에서는 저장소의 run.sh로도 전체를 재현할 수 있다. 이번 서버 실행 명령은 아래와 같다. run-eval.sh는 27일 결과를 먼저 기록한 뒤 개발 결과를 계산한다. 원시 체크포인트와 규칙별 일별 결과는 /home/jio/fcsrl_src/results/e1092에 있다. 환경, 검산 및 체크섬은 /home/jio/fcsrl_src/results/yoo-fcsrl-review-loop/round-0092에 있다.

```bash
bash /home/jio/fcsrl_src/results/yoo-fcsrl-review-loop/round-0092/train.sh
bash /home/jio/fcsrl_src/results/yoo-fcsrl-review-loop/round-0092/run-eval.sh
```

[사전 설계](REFERENCES_AND_DESIGN.md) [시드별 결과](scores.csv) [짝 차이](contrasts.csv) [판정](verdict.json)
