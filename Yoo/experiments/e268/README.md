# e268 수질을 반영한 FCSRL 행동 출력층 학습

과거 실측 NH4와 최대 DO에 공변하는 두 은닉 방향을 찾고, 그 방향 및 출력 편향에서 FCSRL의 실제 가중치를 조정한다. 두 모델의 하루 공기와 두 위반 시간으로 조정 방향과 크기를 결정한다. 동일한 자료·탐색 예산의 e264 주성분 갱신과 비교한다. [사전 설계와 참고 구현](REFERENCES_AND_DESIGN.md)

## 재현

사전 설계 2062274, 구현 3bc1115. 실행은 PLS 좌표의 경로를 전용 quality_pls 폴더에 저장한다. 기존 PCA 출력층에서 두 은닉 계수가 모두 0인 원점 또는 순수 편향 정책의 완결된 운전만 공유한다. 실행이 끝나면 모델·시드·기간별 비교는 comparison.csv, 실제 PLS 가중치는 pls_weights.csv, 종합 판정은 verdict.csv에서 확인할 수 있다.

~~~bash
r=/home/jio/fcsrl_src/results
bash Yoo/experiments/e268/run.sh "$r/e264_head" "$r/e268_water_head"
~~~
