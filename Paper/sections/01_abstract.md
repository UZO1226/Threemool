<!-- owner: none -->
## Abstract

We evaluated FCSRL aeration control on surrogates fitted to Tilburg wastewater records. On 40 validation days, adding risk selection before a predictive shield used 5,929 m³ more air per episode than the shield alone. Combining actor correction, cut-only selection and shielding instead saved 6.54% on the base model. Across five seeds, none saved air while maintaining both ammonium and dissolved oxygen violation rates. On a second surrogate, the air saving disappeared and ammonium violations rose by 0.606 percentage points.
<!-- exp: Yoo/e155 and Yoo/e157 results.md, results commits 7080520 and 77de9a4 -->

## 요약

Tilburg 하수처리장 운전 기록으로 학습한 대리 환경에서 안전 강화학습 기법 FCSRL의 폭기 제어를 평가했다. 같은 정책과 겨울 검증 40일에서 위험 선택을 예측 차단 앞에 두면 차단 단독에 비해 NH4와 DO 위반률의 평균은 낮아졌으나 에피소드당 공기는 기준 모델에서 5,929 m³ 늘었다. 학습 중 정책 출력을 보정하고 실행 시 위험 선택기의 감량 제안만 차단에 넘기자 공기를 6.54% 절약했다. 그러나 공기를 절약하면서 두 위반률을 모두 유지한 시드는 다섯 개 중 하나도 없었다. 과거 자료 148일로 학습한 다른 대리 모델에서는 공기 절감이 재현되지 않았고 NH4 위반률은 차단 단독보다 0.606%p 높아졌다. 같은 정책에 모듈을 하나씩 추가한 비교는 공기 및 수질 지표에서 각 모듈의 기여가 평가 모델에 따라 달라짐을 보여준다.
<!-- exp: Yoo/e155 and Yoo/e157 results.md, results commits 7080520 and 77de9a4 -->
