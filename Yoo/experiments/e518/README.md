# 두 공급 선택의 기회 차이로 45분 명령 결정

같은 과거 모의 운전에서 45분의 공급을 높인 경우와 낮춘 경우를 비교한다. 성공 가능한 후반 명령이 높은 공급에서만 남으면 +1, 낮은 공급에서만 남으면 −1, 양쪽이 같으면 0이다. 현재 실제 공급과 NH4 및 최대 DO 변화로 이 차이를 공정별로 추정한다. 60분에서는 다섯 방식이 같은 수질 및 공급 비용 규칙을 쓴다. [선행 연구 및 설계](REFERENCES_AND_DESIGN.md), [제어](contrast.py)

대조군은 e516의 절대 성공 빈도, 같은 다섯 과거 사례에서 얻은 방향 차이, 전체 과거 날짜의 평균 차이, 공급량만 넣은 회귀다. 시드별 원자료는 `/home/jio/fcsrl_src/results/e518_paired_continuation_contrast`에 저장한다. [독립 검산](verify_results.py)은 기존 분기 정답 및 기준 정책, 선택 방향, 45분 명령이 같을 때 60분에 고른 최종 명령을 대조한다.

~~~bash
bash Yoo/experiments/e518/run_one.sh /home/jio/fcsrl_src/results --seed 10 --pilot
bash Yoo/experiments/e518/run.sh /home/jio/fcsrl_src/results
~~~

시드 10 적합 기간 원본 공정의 12일과 다섯 구성원에서 다섯 방식을 실제 센서 순서대로 모의 운전했다. 45분 잠정 지시, 60분의 최종 지시 및 120전이의 공급과 수질 경로를 각각 보관 분기 선택과 대조했다. e516의 가변 빈도 대조도 같은 명령과 물리 경로를 재현했다. 이 검산 뒤 다섯 시드 평가를 시작했다.
