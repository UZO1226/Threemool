# 발동한 주를 제외하고 FCSRL 폭기의 후속 반응을 학습한 결과

날짜가 속한 주를 발동 규칙 학습에서 빼고 그 주의 발동 시각·요청 행동을 계산한다. 이렇게 만든 요청에서 기존 조건부 취소·폭기 프로파일 선택을 학습한다. 운영 때는 모든 방식이 같은 부하 규칙을 사용한다. [사전 설계](REFERENCES_AND_DESIGN.md), [두 단계의 학습](week_response.py)

같은 표본을 사용한 e306 재현, 같은 수의 다른 날짜를 제외한 대조, 취소만 허용한 조건을 두었다. 한 주의 물리 결과를 바꿔도 그 주를 뺀 발동 규칙은 유지되고 다른 두 조건은 바뀌는 합성 사례를 검산했다. 평가에서는 e306 재현군의 규칙 및 물리 기록 전체가 원본과 일치하는지 확인한다. [주 제외 검산](verify_response.py), [운전 검산](run_response.py)

운전 코드 17855a9. 서버 결과 경로 /home/jio/fcsrl_src/results/e307_week_response.

~~~bash
bash Yoo/experiments/e307/run.sh /home/jio/fcsrl_src/results historical
~~~
