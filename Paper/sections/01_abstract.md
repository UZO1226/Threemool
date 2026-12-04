<!-- owner: none -->
## Abstract

On 40 simulated winter days from Tilburg plant records, a predictive shield cut the violation cost of an ammonium feedback controller from 5.195 to 4.625; the 95% interval for air use included zero. With mismatched shield and evaluation surrogates, both cost intervals included zero. Adding actor correction and action selection to shielded FCSRL saved 6.54% air, but no seed kept both violation rates. Averaging four FCSRL policies cut air by 2.44 to 6.38% and both violation times versus the members alone on training days.
<!-- exp: Park/e86 results.md, Yoo/e156 and Yoo/e157 results.md, commits 2acb791, f3897ed and 77de9a4; Yoo/e1218 and Yoo/e1231 README.md, commits fbc699b and 9778293 -->

## 요약

하수처리 폭기 제어에서 실행 직전에 공기 명령을 수정하는 예측 차단의 효과를 평가했다. Tilburg 처리장 기록으로 적합한 대리 모델의 겨울 40일 모의에서 암모늄 피드백 제어기에 차단을 켜자 합산 위반 비용이 5.195에서 4.625로 줄었고(날짜 블록 95% 구간 −0.960~−0.260), 공기량 차이의 구간은 0을 포함했다. 차단 모델과 평가 모델을 다르게 둔 두 조건에서는 비용 차이의 구간이 모두 0을 포함했다. 차단을 적용한 FCSRL에 출력 보정과 감량 선택을 더하면 공기가 6.54% 줄었으나, 두 위반률을 함께 유지한 시드는 두 평가 모델에서 모두 없었다. 학습된 FCSRL 정책 네 개의 명령을 평균하면 정책 학습일에서 구성원 단독 평균보다 공기가 2.44~6.38% 줄고 두 위반 시간도 짧아졌다. 결과는 모의 운전의 공기 부피와 공정 내 수질 문턱에 한정된다.
<!-- exp: Park/e86 results.md, Yoo/e156 and Yoo/e157 results.md, commits 2acb791, f3897ed and 77de9a4; Yoo/e1218 and Yoo/e1231 README.md, commits fbc699b and 9778293 -->
