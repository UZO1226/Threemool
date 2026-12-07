# Tilburg 공개 구현과 세 호기조 사이의 유량 이동을 대조하는 방법

같은 대회 원자료와 외부 공개 구현의 소속, 예측 목표, 평가와 물리적으로 조작하는 입력을 확인한다. 별도로 공통 학습 188일에서 총량이 거의 그대로일 때 두 호기조의 공급이 반대로 움직인 관측이 있는지 센다. 앞뒤 15분의 수질을 특정 정책의 개입 효과라고 해석하지 않는다.

|결정|근거 및 차이|검산|
|---|---|---|
|구역과 센서의 대응을 고정한다.|[Kaggle 원자료 설명](https://www.kaggle.com/competitions/dynamic-modeling-of-wastewater-treatment-process/data), [주최자 ASM1 수로 구현](https://gitlab.com/sbrml/kagglecompetition/-/blob/e06001279a93e5b18928b3405c71371259ffe273/python/s_competition.py). 반응조 연결, 고정 산소 가정, 샘플 유입과 경쟁용 전체 자료의 차이를 확인했다. [주최자 답변](https://www.kaggle.com/competitions/dynamic-modeling-of-wastewater-treatment-process/discussion/445919).|Li 연구실 공개 교육 자료의 원본 온라인 및 동적 유입 파일을 CRLF로 정규화한 SHA256을 팀 e30과 대조한다.|
|총량이 비슷한 기록에서 호기조 1, 2, 3 사이의 유량 반대 변화를 모두 센다.|[Lozano Avilés 등의 현장 연구 3절](https://www.mdpi.com/1424-8220/20/15/4342)은 말단 질소와 구역 DO 설정값을 연결하고 밸브와 송풍기를 조정했다. 해당 시설의 40% 이상 에너지 감소에는 설비 및 다른 운전 개선도 포함된다. 제어기 코드 공개 여부나 Tilburg에서의 재현은 확인하지 못했다.|같은 학습일의 15분 인접 행, 유한하고 음이 아닌 유량, 앞 총량 양수. 총량의 절대 변화가 직전 총량의 1% 이하, 두 구역은 각각 반대 방향으로 직전 총량의 1% 이상 변화하고 나머지 세 구역은 각각 0.5% 이하 변화. 여섯 방향을 모두 게시한다. 단위는 시점과 고유 날짜이며 공통 평가 기간 및 수질 결과는 사용하지 않는다.|
|공개 예측 파일에서 지표를 복원한다.|[외부 모델](https://github.com/hydrodrip-limited/wwtp/blob/c886effb53482a197feafc6dea4b7b3b313dc7d5/src/wwtp/model.py), [시계열 입력 생성](https://github.com/hydrodrip-limited/wwtp/blob/c886effb53482a197feafc6dea4b7b3b313dc7d5/src/wwtp/data_prep.py).|각 실행의 params/target, params/architecture 및 해당 실행의 예측 CSV를 짝짓는다. 15분 연속이며 직전 실제값이 존재하는 같은 시각에서 농도 유지와 비교한다. 외부 공개 예측의 날짜 일부는 우리 평가 날짜와 겹친다. 이 비교는 운전 정책 선택 또는 외부 독립 검증에 쓰지 않는다.|

팀 main b8e0d8e3, Lee 및 Park README와 RESULT, Lee/e83, Park/e110, 열린 PR 292, 446, 447, 448, 602를 대조했다. 팀 Yoo/e1135는 구역 비율을 과거 값으로 대체해 재생을 조사했고, e580은 미래 배분 및 유입으로 시간 계획을 비교했다. e104는 총공기 증감 뒤 수질 예측을 검증했다. 여기서는 기록된 총공기가 거의 같은 조건에서 공간적으로 반대 방향을 보인 경우를 확인한다.
