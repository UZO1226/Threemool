# Tilburg Kaggle 구현 조사와 호기조 사이 유량 배분

## 대회에서 개선한 지표

공통 데이터는 Tilburg 대회 자료다. 초기 Yoo/e02의 덴마크 Avedøre 자료와 구분했다. 2026년 12월 7일 공개 브라우저 기준 Code 탭은 공개 노트북 0개를 표시했다. 리더보드에는 6팀, 38건 제출이 있고 비공개 평가 1위 Syed Usama Imtiaz 팀 124.60207, 2위 ModelEAU 팀 139.69068이다. 지표는 암모늄과 질산염을 가중한 방류수질 EQ의 RMSE다. 대회 주최자는 방법 요약을 이메일로 받았고, 2위 팀의 Loes Verhaeghe는 공개 토론에서 PeePyPoo 스크립트로 공정 모형을 구성한 경험을 남겼다. 1위 최종 소스나 2위 최종 보정값은 이번 조사에서 확인하지 못했다. [대회 평가](https://www.kaggle.com/competitions/dynamic-modeling-of-wastewater-treatment-process/overview/evaluation), [순위표](https://www.kaggle.com/competitions/dynamic-modeling-of-wastewater-treatment-process/leaderboard), [Code](https://www.kaggle.com/competitions/dynamic-modeling-of-wastewater-treatment-process/code), [참가자 질문](https://www.kaggle.com/competitions/dynamic-modeling-of-wastewater-treatment-process/discussion/445919)

## 확인한 코드와 지표

주최자 코드는 무산소조, 통성조, 세 호기조, 침전조와 반송을 ASM1으로 연결한다. 세 호기조는 ASM1_constO를 사용한다. 이 공개본은 미보정 공정 모형이다. GitLab 유입 파일은 예시이며 대회 전체 유입 파일은 Kaggle 배포본을 써야 한다고 주최자가 밝혔다. Li 연구실은 같은 대회를 바탕으로 다섯 구역 공기량, 유입량, 수온을 받아 구역 DO와 말단 질소를 예측하는 교육 자료를 공개했다. 이 저장소의 원본 학습 입력 두 파일은 줄바꿈을 맞추면 팀 SHA256과 일치한다. [주최자 코드](https://gitlab.com/sbrml/kagglecompetition/-/blob/e06001279a93e5b18928b3405c71371259ffe273/python/s_competition.py), [Li 교육 자료](https://github.com/Li-Research-Group/id3ea-wwtp/tree/3d62f08d2854fb3dee259daf767441bb5f2a5d66)

외부 Hydrodrip 구현은 기본 입력 7개를 8개 시점의 창으로 만들어 다음 한 시점의 NH4 또는 DO를 예측한다. 단일 SimpleRNN과 LSTM 층을 바꾸되 동일한 50유닛과 50에포크를 사용했다. 저장소 최상위 README의 대표 수치와 실행별 예측 기록이 일치하지 않아, 아래 표는 공개 CSV의 예측과 해당 실행의 목표 변수로 재계산했다. 실제값은 위 Tilburg 원본 같은 시각과 대조해 최대 절대 차이 0.000001 mg/L 미만이었다. [모형 구조](https://github.com/hydrodrip-limited/wwtp/blob/c886effb53482a197feafc6dea4b7b3b313dc7d5/src/wwtp/model.py), [실행별 기록](https://github.com/hydrodrip-limited/wwtp/tree/c886effb53482a197feafc6dea4b7b3b313dc7d5/wwtp_rnn_mlflow/wwtp_rnn_bundle/mlruns/248838729491991513)

|같은 5,176개 시각의 15분 예측 RMSE, mg/L|SimpleRNN|LSTM|직전 센서 유지|
|---|---:|---:|---:|
|NH4|1.425|1.762|0.490|
|제3호기조 DO|0.454|0.410|0.215|

농도 유지 대조는 운전 중 관측 가능한 직전 목표 수질을 사용하며 외부 신경망 입력에는 그 센서가 없다. 이 표는 그 정보 차이를 포함한 실제 선택지의 비교다. 기록 유량 아래에서 예측했기 때문에 공기를 바꿀 때 어느 정책이 효과적인지 판정할 수 없다. [독립 계산표](public_predictions.csv)

## 현장 결과를 옮길 수 있는 지점

스페인 San Pedro del Pinatar의 Lozano Avilés 등은 마지막 조 NH4로 폭기 기동과 정지를 정하고, 출구 질소와 각 조 DO에 따라 구역별 산소 설정값을 조정했다. 40% 초과 에너지 절감은 설비 재설계와 운영 개선을 포함한 전체 결과다. Tilburg 현장의 기본 운전도 암모늄과 DO의 캐스케이드이므로 단순히 같은 캐스케이드를 도입했다는 주장은 성립하지 않는다. [현장 논문 방법과 결과](https://www.mdpi.com/1424-8220/20/15/4342), [Tilburg 원자료 설명](https://www.kaggle.com/competitions/dynamic-modeling-of-wastewater-treatment-process/data)

Yoo 환경은 FCSRL 및 Park의 총공급량에 기록된 구역 비율을 곱한다. 호기조 1, 2, 3에 해당하는 Q_air_3, Q_air_4, Q_air_5가 개별 측정되며 DO_1, DO_2, DO_3가 대응한다. 공통 학습 188일의 같은 날 인접한 17,860쌍 중 총량 변화 1% 이내는 4,890쌍이었다. 직전 총공급의 1% 이상이 한 조에서 감소하고 다른 조에서 증가하며 나머지 세 구역 변화가 각각 0.5% 이하인 경우를 조사했다. 호기조 1 감소 및 2 증가가 201회, 99일로 여섯 방향 중 가장 많았다. 반대 방향은 25회, 24일이었다. 계측 유량의 자연 변동이므로 직접 밸브를 조작한 효과나 수질 개선으로 해석하지 않는다. [여섯 방향 집계](redistribution.csv), [우리 환경 구현](../e30/darrow_env.py), [Park 차단](../../../Park/code/min_brake.py)

첫 응용은 총량을 고정하고 호기조 1과 2의 배분만 소폭 이동시키는 것이다. 현재 상태에서 과거에 비슷한 배분이 실제 있었는지 확인하고, 구역별 후보를 Park와 환경이 같은 값으로 평가하도록 해야 한다. 같은 날짜와 같은 총량에서 배분 유지와 이동을 비교하고, 같은 총량에서 NH4 및 DO가 개선된 경우에만 총량 감량을 따로 시험한다. 구역 독립 조작 가능 여부와 변경 후의 산소 및 질소 응답은 현장 자료에 의한 추가 검증 대상이다. 원래 총량만 조절하는 공통 규약에서 행동 공간을 넓히는 별도 시뮬레이션으로 표시한다. [사전 기준](REFERENCES_AND_DESIGN.md), [재계산 스크립트](check.py)
