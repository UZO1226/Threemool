# 과거 날짜별로 짝지은 행동 비용을 이용한 회복 제어

고정된 e324 일정에서 90분 동안 허용할 PI 보정 권한을 고른다. 시험 직전과 비슷한 과거 상태에서 각 권한이 남긴 수질·공급 차이를 추정해 두 공정에서 불리한 쪽도 고려한다. 12일과 83일, 근접 날짜와 전체 날짜 평균을 교차 비교한다. 최종 평가는 다음 날 06:12까지의 실제 모의 운전이다. [훈련일·평가·대조군 설계](REFERENCES_AND_DESIGN.md), [짝지은 훈련 자료](archive.py), [행동 비용 추정](value.py)

```bash
bash Yoo/experiments/e380/run.sh /home/jio/fcsrl_src/results
OPENBLAS_NUM_THREADS=1 /home/jio/fcsrl_src/.venv-skl191/bin/python Yoo/experiments/e380/value.py /home/jio/fcsrl_src/results
```

원자료는 /home/jio/fcsrl_src/results/e380_action_values 아래 시드·모형·시작일별 NPZ에 저장한다. 각 파일에는 다섯 구성원의 관측과 네 행동의 당일·익일 물리량이 있다. 구성 배치는 e326와 같고 기준 운전의 당일·익일 부피를 e326와 대조한다. 확인용 동결 일정의 12개 확인일 시작 명령은 e324와 대조한다.
