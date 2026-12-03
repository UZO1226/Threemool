# 과거 관측으로 남긴 후보 안에서 물리 결과가 좋은 공급 순서를 찾을 수 있는가

현재 관측을 사용하는 순위, 절편 순위, 균일 무작위로 각각 1, 3, 5, 11개 후보를 남긴다. 두 날짜 이상의 성숙 운전이 있을 때만 바꾸며 그 밖에는 e461과 같은 제어를 한다. 남은 후보 안에서는 해당 공정의 미래 물리 결과를 알고 가장 높은 순위를 선택한다. 모든 미래 최상위 동점을 인정해 후보 집합의 포함률을 계산한다. 무작위 집합은 비복원 조합의 정확한 물리 기댓값에 대해 동일한 수질과 절감 판정을 계산한다. [사전 설계](REFERENCES_AND_DESIGN.md), [후보 추출과 집계](shortlist.py)

~~~bash
bash Yoo/experiments/e462/run.sh /home/jio/fcsrl_src/results
/home/jio/fcsrl_src/.venv-skl191/bin/python Yoo/experiments/e462/verify.py /home/jio/fcsrl_src/results --check-live
~~~

시드 10 적합 원본에서 단일 후보의 지시는 e461의 두 실제 제어와 일치했다. 전체 집합은 성숙 경로에서 e453의 모형별 최적 선택을 재현했다. 세 후보 무작위 집합은 165개 조합의 최소 순위를 직접 세어 같은 선택 확률을 확인했다. 대용량 가중치와 지시 자료는 e462_ranked_flow_candidates에 보관한다.
