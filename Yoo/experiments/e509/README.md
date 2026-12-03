# 첫 공급 전후 FCSRL 요청 반응으로 복귀 뒤 공급 부피를 예측하는 제어

기존 이웃이 예측한 공급 비용 중 FCSRL·Park로 복귀한 시점 이후의 후보별 부피 차이를 보정한다. 직전 및 현재의 측정값에서 수질 다섯 개와 나머지 여섯 입력을 차례로 교체해 같은 배우의 요청을 네 번 구한다. 수질 변화의 몫과 나머지 입력의 몫, 그 합을 단독으로 쓰거나 두 몫을 따로 쓴다. 무보정 대조의 45분 결정은 e500 실측 제어와 같다. [연구 근거 및 설계](REFERENCES_AND_DESIGN.md), [운전 및 비용 예측](rebound.py), [원 궤적 독립 재적분](verify_results.py)

~~~bash
bash Yoo/experiments/e509/run_one.sh /home/jio/fcsrl_src/results --pilot --seed 10
bash Yoo/experiments/e509/run.sh /home/jio/fcsrl_src/results
~~~

시드 10 적합 원본 12일·다섯 구성원의 파일 재생 결정 및 120전이를 다섯 방법 각각의 시간순 폐루프 운전과 대조했다. 모든 명령과 경로가 일치했다. 무보정 대조의 e500 재현과 과거 이웃이 있는 결정도 확인한 뒤 다섯 시드 평가를 시작했다.
