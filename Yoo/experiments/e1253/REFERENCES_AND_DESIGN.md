# 실행 유량 피드백이 공통 차단에서 제어기 비교를 바꾸는가

Åström과 Rundqwist의 [Back-calculation and Tracking 절](https://cse.lab.imtlucca.it/~bemporad/teaching/controllodigitale/pdf/Astrom-ACC89.pdf)에서 조작기의 출력과 요구 출력 차이를 다음 적분 상태로 되먹이는 개입을 확인했다. [python-control의 사례](https://python-control.readthedocs.io/en/latest/examples/cruise-control.html)는 포화 전후의 출력을 되먹인다. 원 논문 저자의 구현은 확보하지 않았다. 여기서는 포화 외에도 Park 차단이 유량을 올리거나 내린다. 속도형 PI에서 직전 내부 유량을 실행값으로 치환하는 1스텝 추적을 시험한다. 이는 기존 기법의 대조 실험이다.

팀 구현 9c0f8da, Park/code/baselines_darrow.py ABAC.__call__은 제안 유량을 자기 상태로 보관한다. e1252 controllers.py는 차단 이후 이를 갱신하지 않는다. Park e109, e110은 같은 차단 아래 비교와 모형 간 재현을 다뤘고 Yoo e17은 BSM1 DO 제어와 포화를 다뤘다. Lee, Park 기록과 열린 PR 대조에서 이 DARROW 비교를 찾지 못했다.

원 ABAC A와 추적 제어기 T 각각의 설정은 3.2, Kp 4000, Ki 1600이다. T는 차단을 거쳐 env.step이 반환한 실제 유량을 다음 호출의 controller.air에 반영한다. 오차 상태와 초기화, 두 모형, 구성원 5개, 95개 15분 구간, 33일 앞16 뒤17, 고정 차단, 기록의 구역 배분과 유입은 e1252와 같다. A를 새로 실행해 원경로와 비교한다. Y와 B의 e1252 고정 원경로를 사용한다. 정책 학습 및 추가 설정 탐색은 없다.

가설 1. 앞 기간 두 모형 각각에서 T의 평균 절대 차단 보정(각 15분 실행과 요구 유량 차의 절댓값을 적분한 일평균)이 A보다 20% 이상 작다. 여러 번 위아래로 고쳐 순합이 상쇄되는 문제를 피한다. 가설 2. T 대 A, 그리고 B 대 T와 Y 대 T 각각에서 기간 및 모형 네 칸 모두 공기 1% 이상 절감과 NH4>4 및 구역 최대 DO>2 위반 시간이 각각 비증가한다. 날짜마다 구성원을 평균하고 공기 절감은 두 기간 평균 간 비율로 계산한다. 하나라도 실패하면 해당 일관성 가설은 미달이다. 두 가설은 별도로 판정한다. 재사용 개발 자료의 기전 대조이며 현장 인과 효과는 평가하지 않는다.
