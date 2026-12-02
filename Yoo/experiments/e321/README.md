# 같은 날짜 및 평균 요청에서 앞뒤 90분 배율의 차이

절반 차이, 원래 차이, 평탄화 모두 적합과 확인을 함께 통과한 시드는 10 하나였다. 시드 13 확인에서는 절반 차이에서 원본 공기의 절감률이 -0.114%에서 +0.078%로 바뀌었고, 재적합에서도 수질을 지켰다. 평탄화에서는 같은 시드의 재적합 최대 DO 초과시간이 하루 0.25분 늘었다. 시드 13은 세 방식 모두 적합을 통과하지 못했다. [수질 및 공급량](historical_metrics.csv), [공동 판정](historical_verdict.csv)

세 방식은 같은 시각에 같은 종류의 요청을 냈다. 비대칭 요청이 있었던 적합 16/60건, 확인 9/60건 모두에서 차이를 줄이거나 없애면 실제 공급 공기가 달라졌다. 그 밖의 날에는 두 공정 모두 95전이의 공기와 수질 경로가 일치했다. 시드와 운전 날짜에 걸쳐 합산한 공급 차이의 부호는 적합에서 두 공정이 달랐다. [대응 요청의 공급 차이](pulse_effects.csv), [사전 설계](REFERENCES_AND_DESIGN.md)

재현 명령은 `bash Yoo/experiments/e321/run.sh /home/jio/fcsrl_src/results historical`이다. 원시 저장 경로는 /home/jio/fcsrl_src/results/e321_pulse_contrast 다.
