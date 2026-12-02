# 90분 전 유입 부하로 평탄 요청의 앞뒤 순서를 선택

e310이 당일 한 번 평탄 요청을 실제로 보낸 시점에서 당일 90분 전 유량과 유입 NH4를 읽을 수 있을 때만 배율 순서를 바꾼다. 원래 선택기가 개입을 한 슬롯 뒤로 미뤘으면 실행 슬롯에서 새 측정값을 받는다. 부하 변화가 없는 날과 첫 슬롯은 원 요청을 유지한다. [설계](REFERENCES_AND_DESIGN.md), [제어 및 검산](trend.py)

합성 운전에서 상승과 하락에 따라 반대 순서를 선택했고 곱이 같은 두 유입 조합은 평탄 요청을 유지했다. 개입 뒤 모든 유량을 바꿔도 처음 3시간에 선택한 순서와 이후 요청 일정이 같았다. 재현 명령은 `bash Yoo/experiments/e322/run.sh /home/jio/fcsrl_src/results historical`이다. 원시 저장 경로는 /home/jio/fcsrl_src/results/e322_pulse_order 다.
