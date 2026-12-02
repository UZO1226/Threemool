# 수질 집단에 따라 검사 시각만 나누는 폭기 제어

시작 수질 집단에 따라 검사 시각과 반응을 둘 다 분리, 시각만 분리, 반응만 분리, 둘 다 공유하는 네 운전을 비교한다. 지정 시각의 실제 학습 관측으로 반응을 다시 적합한다. [사전 설계](REFERENCES_AND_DESIGN.md), [제어기](components.py)

같은 시각에 집단별로 다른 프로파일이 이득인 합성 경우와 집단별 이득 시각이 다른 경우를 구분했다. 시각을 배정했지만 최선의 반응이 취소인 경우도 검산했다. 실행 코드 96b6a18. [합성 검산](verify_components.py)

~~~bash
bash Yoo/experiments/e316/run.sh /home/jio/fcsrl_src/results historical
~~~
