# e179 Uster 시설에서 FCSRL 보조 표현과 NH4 진입 경보

새 시설의 과거 기록으로 다시 적합했다. 20분 관측에서 현재 NH4가 4 mg N/L 이하일 때 1시간 내 한 번이라도 4를 넘을지 예측했다. 6개 반응조에 같은 날짜 분할을 사용했다. 평가 120일의 정상 시작 34,347개 중 양성 창은 5,425개였다. 한 사건에 인접한 경보가 여러 개 있을 수 있다.

| 방법 | 고정 문턱 검출 | 고정 문턱 오경보 | 평가 오경보 289개에서 검출 |
| --- | ---: | ---: | ---: |
| NH4 기울기 | 267 | 199 | 341 |
| 원 관측 MLP | 737 | 211 | 820 |
| 지도 인코더 | 782 | 274 | 801 |
| 실측 FCSRL 보조 표현 | 786 | 276 | 794 |

같은 평가 오경보에서 학습한 세 방법은 기울기보다 잘 예측했다. 표현의 추가 기여는 사전 기준에 미달했다. 지도 인코더 대비 고정 문턱 차이는 검출 +4개(7일 날짜 블록 95% 구간 약 −29~36), 오경보 +2개(−23~28)였다. 이 시설에서 정책의 공기 절감량과 행동 변경 효과는 평가하지 않았다. [전체 시드와 기준선](metrics.csv), [쌍차 구간](intervals.csv), [사전 근거와 대조](REFERENCES_AND_DESIGN.md).

## 재현

원자료는 [Eawag Uster](https://doi.org/10.25678/0003H2)의 Uster_MonitoringData.csv, SHA256 85a4bb2dff734797aa334e4c28becbdcc017fcb792d0e7ca636db7d372f7fe42. 서버 경로는 /home/jio/fcsrl_src/results/external-data-scout-20261201/Uster/Uster_MonitoringData.csv. 실행 커밋 8df7982, 자료 적합과 문턱 보정에는 평가 날짜를 제외했다. 미래의 실제 공급량과 수질은 표현의 훈련용 보조표적 구성에 사용한다. 조회 시 입력은 현재와 과거 관측이다. 운전 단계, 자료 품질 필터에 따른 선택 편향, 경보 중복과 한 시설이라는 한계가 남는다.

```sh
PYTHONPATH=/home/jio/fcsrl_src/FCSRL /home/jio/fcsrl_src/.venv-skl191/bin/python Yoo/experiments/e179/run.py
```

시드 0, 1, 2. 전체 행별 점수, 실행 로그와 요약 표는 /home/jio/fcsrl_src/results/e179/main에 있다. 종료 코드 0.
