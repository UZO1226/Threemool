# 3시간 감량의 전반 또는 후반 폭만 절반으로 완화한 운전

원래 FCSRL의 예정 감량 폭을 전반 90분에서만 절반으로 완화한다. 후반만 완화, 양쪽 완화, 기존 양 구간 운전을 비교한다. 기존 증량 명령은 유지한다. 같은 날의 무개입 FCSRL과 Park 대비 공급, NH4 및 DO를 다음 날 06:12까지 집계한다. [근거 및 설계](REFERENCES_AND_DESIGN.md), [명령과 경로 검산](doses.py), [물리량 집계](report.py)

```bash
bash Yoo/experiments/e354/run.sh /home/jio/fcsrl_src/results
/home/jio/fcsrl_src/.venv-skl191/bin/python Yoo/experiments/e354/report.py /home/jio/fcsrl_src/results
```

원자료는 서버의 /home/jio/fcsrl_src/results/e354_half_cuts 아래 시드, 기간, 공정별 폴더에 저장한다.
