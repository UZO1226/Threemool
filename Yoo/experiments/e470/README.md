# 두 실행 유량에 대한 예측 차이로 후반 공급 순서를 고르는 제어

Park 차단을 거친 현재 두 유량에서 높은 유량의 FCSRL 다음 잠재 상태 예측과 낮은 유량의 예측을 뺀다. 과거 이용 가능 자료에서 구한 다섯 성분으로 현재 11개 순서의 확률을 산출한다. 두 대조는 같은 학습 상태에 무작위 행동 예측층을 연결한 경우와 원 센서에 유량 차이를 곱한 경우다. [근거와 판정 기준](REFERENCES_AND_DESIGN.md), [실행 코드](contrast.py)

시드 10 적합 원본 공정에서 세 방법의 120전이 및 기존 제어 재현을 먼저 확인했다. 두 유량이 같을 때 영벡터인지, 뒤집었을 때 부호가 바뀌는지 확인했다. 전체 운전 원자료는 e470_guarded_action_contrast 아래 시드별로 보관한다.

~~~bash
bash Yoo/experiments/e470/run.sh /home/jio/fcsrl_src/results
/home/jio/fcsrl_src/.venv-skl191/bin/python Yoo/experiments/e470/verify.py /home/jio/fcsrl_src/results
~~~
