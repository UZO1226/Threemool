<!-- owner: none -->
## Abstract

On 40 winter days simulated from Tilburg plant records, a predictive shield reduced the mean violation cost of an ammonium feedback controller from 5.195 to 4.625. The paired 95% interval for the change in air use included zero. When the shield and evaluation used different process surrogates, both cost intervals included zero. Adding actor correction and action selection to shielded FCSRL saved 6.54% air on the base surrogate, but none of five seeds saved air while maintaining both violation rates on either surrogate.
<!-- exp: Park/e86 results.md, Yoo/e156 and Yoo/e157 results.md, commits 2acb791, f3897ed and 77de9a4 -->

## 요약

하수처리 폭기 제어에서 실행 직전에 공기 명령을 수정하는 예측 차단의 효과를 평가했다. Tilburg 처리장 기록으로 적합한 기준 대리 모델에서 겨울 40일을 모의한 결과, 동일한 암모늄 피드백 제어기에 차단을 켜자 에피소드당 합산 위반 비용이 5.195에서 4.625로 감소했다. 날짜 블록 95% 구간은 비용 차이에서 −0.960~−0.260이었고 공기량 차이에서는 0을 포함했다. 차단 모델과 평가 모델을 서로 다르게 둔 두 조건에서는 비용 차이의 구간이 모두 0을 포함했다. 차단을 적용한 안전 강화학습 정책 FCSRL에 출력 보정과 감량 선택을 추가하면 기준 모델에서 평균 공기량은 6.54% 줄었다. 그러나 공기를 줄이면서 암모늄과 용존산소 위반률을 모두 유지한 시드는 두 평가 모델에서 각각 0/5였다. 결과는 모의 운전에서 측정한 공기 부피와 공정 내 수질 문턱에 한정된다.
<!-- exp: Park/e86 results.md, Yoo/e156 and Yoo/e157 results.md, commits 2acb791, f3897ed and 77de9a4 -->
