<!-- owner: none -->
## Abstract

Does predictive shielding improve water quality at a given air volume? In simulations based on Tilburg plant records, shielding ammonium feedback control reduced the ammonium exceedance rate by 0.34 percentage points across four air-matched operating points on 41 days (95% interval 0.17 to 0.53). An episode mixture matched air within 1% for all five policy seeds on reused validation dates, reducing both ammonium and dissolved oxygen exceedances. Applied to FCSRL against shielded feedback control on 17 other days, it met the same tolerance for one of five seeds. The added benefit of the learned policy at matched air remains unresolved.
<!-- exp: Park/e108 results.md, Lee/e83 README.md, Yoo/e1375 controller_differences.csv and verdict.json, commits 84dc8f73, fc8629a3 and 149153b3 -->

## 요약

하수처리장에서 공급하는 공기량을 맞춰도 예측 차단은 수질 위반을 줄이는가? Tilburg 처리장 기록으로 모의한 41일에서 암모늄 피드백 제어기의 차단 유무를 비교했다. 평균 공기량을 보간해 맞춘 네 운전점에서 차단은 암모늄 위반률을 평균 0.34%p 낮췄다(감소폭의 95% 구간 0.17~0.53%p). 별도의 검증에서는 두 운전점 중 하나를 에피소드마다 실행해 다섯 학습 시드 모두에서 기준 정책과 공기량을 1% 이내로 맞췄고 암모늄 및 용존산소 위반률을 각각 1.56%p, 0.16%p 낮췄다. 그러나 이 방법을 옮겨 다른 17일에서 같은 차단을 쓰는 학습 정책과 피드백 제어기를 비교하자 허용치를 지킨 시드는 하나였다. 예측 차단은 일부 모의 조건에서 같은 공기량으로 수질을 개선했으나, 학습 정책 자체가 더 나은지 판단하기에는 두 제어기가 실제 사용한 공기량 차이가 컸다.
<!-- exp: Park/e108 results.md, Lee/e83 README.md, Yoo/e1375 controller_differences.csv and verdict.json, commits 84dc8f73, fc8629a3 and 149153b3 -->
