# 실험 재현 안내

Linux x86_64와 Bash 기준이다. 원본 논문 재현은 시뮬레이터가 관측을 생성한다. 하수처리 제어 실험은 Kaggle의 Tilburg 기록 두 파일에서 시작한다. 저장소에 포함된 결과만 확인할 때는 [README의 검산 명령](../README.md#실행-방법)과 Python 3만 있으면 된다.

## 1. 공통 환경 설치

Git, uv를 준비한다. 팀이 검증한 환경은 Python 3.10.19, PyTorch 2.14.1의 CUDA 13.0 빌드, Safety Gymnasium 1.0.0, Gymnasium 0.28.1, MuJoCo 2.3.3이다. 원본 학습에는 CUDA 13.0을 지원하는 NVIDIA 드라이버와 GPU가 필요하다. 아래 공정 예제의 학습과 평가는 같은 환경에서 CPU로 수행한다. [uv 설치](https://docs.astral.sh/uv/getting-started/installation/), [원본 실행 기록](../Yoo/experiments/e01/README.md)

이미 팀 저장소를 복제했다면 `cd Threemool` 이후부터 진행한다. 명령은 같은 터미널에서 팀 저장소 루트를 작업 폴더로 사용한다.

```bash
git clone https://github.com/UZO1226/Threemool.git
cd Threemool
git clone https://github.com/czp16/FCSRL.git ../FCSRL
git -C ../FCSRL checkout d882b91054d52c7a63a18a21f7db67bbbed82b63

export UV_LINK_MODE=copy
uv venv --python 3.10.19 ../threemool-venv
source ../threemool-venv/bin/activate
uv pip install torch==2.14.1 --torch-backend=cu130
uv pip install safety-gymnasium==1.0.0 numpy==1.23.5 pandas==2.3.3 scikit-learn==1.7.2 tqdm==4.70.1 pyyaml==6.0.3 wandb==0.31.0
uv pip install -e ../FCSRL
```

GPU를 쓰기 전에 실제 연산을 확인한다. RTX 3090에서 아래 명령은 장치별로 `512.0`을 출력한다.

```bash
python - <<'PY'
import torch
print(torch.__version__, torch.version.cuda, torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    a = torch.ones(8, 8, device=f"cuda:{i}")
    print(torch.cuda.get_device_name(i), (a @ a).sum().item())
PY
```

## 2. 원본 논문 구동

가중치는 처음부터 학습하고 Weights & Biases 기록은 로컬에 저장한다. 한 과제와 시드부터 실행하려면 다음 명령을 쓴다. 이 명령은 PointGoal1의 원본 25 epoch를 모두 학습한다.

```bash
python Yoo/experiments/e01/run_repro.py --fcsrl ../FCSRL --out ../pointgoal1-seed100 \
  --tasks PointGoal1 --seeds 100 --jobs 1 --gpus 0
```

`../pointgoal1-seed100/test_by_epoch.csv`에 시드와 epoch별 `test_reward`, `test_cost`가 기록된다. 팀이 수행한 6과제와 시드 5개의 전체 설정은 아래와 같다. GPU 한 장에서도 순차 실행할 수 있다. 팀의 3090 두 장, 동시 3작업 기준 기록은 약 23.5시간이다. [실제 30회 평가 CSV](../Yoo/experiments/e01/test_by_epoch.csv)

```bash
python Yoo/experiments/e01/run_repro.py --fcsrl ../FCSRL --out ../fcsrl-all --jobs 1 --gpus 0
```

## 3. DARROW 공정 구동

**데이터 준비.** Kaggle 대회에서 제공하는 압축을 풀고 `train_val_test_online_dataset.csv`와 `train_val_test_dynamic_influent.csv`를 같은 폴더에 둔다. 아래에서는 그 폴더가 팀 저장소 바로 옆의 `darrow-data`라고 가정한다. 다른 곳에 풀었다면 `DARROW_DIR`만 바꾼다. 첫 파일은 15분 센서 관측, 둘째 파일은 15분 격자로 보간할 유입 성분이다. 대회 제출용 `evaluation_*`에는 반응조 수질 정답이 없다. [Kaggle 원자료](https://www.kaggle.com/competitions/dynamic-modeling-of-wastewater-treatment-process/data), [입력 파일 SHA-256과 날짜 목록](../Yoo/experiments/e30/data_manifest.json)

```bash
export DARROW_DIR="$PWD/../darrow-data"
export RUN_DIR="$(mktemp -d ../darrow-run.XXXXXXXX)"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python Yoo/experiments/e30/prepare.py --raw "$DARROW_DIR" --out "$RUN_DIR/prepared"
```

이 단계에서 학습 188일, 개발 40일, 보류 41일을 시간순으로 나눈다. `prepared/data_manifest.json`에 분할과 입력 해시가 남고 `data.pkl`, `surrogate.pkl`, `prior.pt`가 생성된다. 아래 두 예제는 같은 산출물을 사용하며, 각각 독립적으로 실행할 수 있다. 여기서 만드는 e30 모델은 DO 채널 대응을 수정하기 전 버전이다. 수정 모델의 조건과 결과는 별도로 기록했다. [e30 준비 및 학습 코드](../Yoo/experiments/e30/README.md), [e35 센서 대응 수정](../Yoo/experiments/e35/README.md)

### FCSRL 학습 확인

```bash
python Yoo/experiments/e30/train.py --method fcsrl --seed 0 --updates 1 \
  --prepared "$RUN_DIR/prepared" --out "$RUN_DIR/fcsrl-s0"
cat "$RUN_DIR/fcsrl-s0/metrics.json"
```

학습 1회면 `steps`가 6,080이고 개발 40일과 모델 구성원 5개를 조합해 `val_final.n_episodes`가 200이다. 실제 본 학습은 시드당 66회(401,280전이)다. 이를 재현하려면 `--updates 66`과 새 출력 폴더를 사용한다. PPO-Lag 대조군은 같은 준비 자료와 시드에서 `--method ppo`를 쓴다. [전체 학습 조건과 결과](../Yoo/experiments/e30/results.md)

### 같은 ABAC에서 차단만 켜고 끄기

아래 예제는 박성현의 차단과 ABAC 설정을 불러와 첫 개발일을 모델 구성원 5개에서 95스텝씩 모의 운전한다. e30 모델에서 코드 연결을 확인하는 한 날짜 예제다. 팀이 보고한 41일 비교에는 별도로 네 운전점의 공기량 보간과 날짜 블록 재표집을 적용했다. [차단과 제어기 설정](../Park/experiments/e86/run_e86.py), [41일 비교의 운전점과 결과](../Park/experiments/e108/results.md)

```bash
PYTHONPATH=Park/experiments/e86 python - "$RUN_DIR/prepared" <<'PY'
import sys
from pathlib import Path
from run_e86 import ABAC, BatchEnv, Dynamics, KP, KI, SP, brake, load_days
from darrow_env import evaluate

prepared = Path(sys.argv[1])
splits, data = load_days(prepared / "data.pkl")
model = Dynamics(prepared / "surrogate.pkl")
for name, shield in [("OFF", None), ("ON", brake(model))]:
    env = BatchEnv(data, model)
    result = evaluate(env, splits["val"][:1], ABAC(env, SP, KP, KI), shield=shield)
    print(name, result["n_episodes"], f'{result["air_m3"]:.0f}', f'{result["cost"]:.2f}')
PY
```

출력 열은 차단 상태, 에피소드 수, 평균 공급 공기량(m³), 하루 평균 합산 위반 횟수다. 위 환경에서 첫 개발일의 출력은 `OFF 5 74806 0.00`과 `ON 5 74806 0.00`이다. 이날은 두 조건 모두 위반이 0회였다. 전체 날짜에서의 차단 효과는 [개발 40일의 짝 비교](../Park/experiments/e86/results.md)에서 확인할 수 있다.

## 4. 예산 관측 결과 검산

e1378은 같은 13입력 FCSRL에서 남은 부피와 남은 스텝 수를 관측한 정책(aware)과 두 입력을 0으로 둔 정책(masked)을 비교한다. 겨울 41일에 모든 에피소드의 공기 부피를 80,000 m³로 맞췄다. 지표 total은 암모늄 상한 초과율과 최대 DO 상한 초과율을 더한 값이다. 같은 스텝에서 둘 다 초과하면 두 번 센다. 표의 차이는 예산 관측 정책에서 대조군을 뺀 값이며, 괄호는 날짜 단위 5일 블록을 10,000회 재표집한 95% 구간이다.

| 대조 조건 | DO 대응을 수정한 188일 학습 모델 (%p) | 과거 108일 학습 모델 (%p) |
| --- | ---: | ---: |
| 고정 차단, 관측군에서 차폐군을 뺀 차이 | −3.553 (−4.237, −2.826) | −3.496 (−4.191, −2.814) |
| 고정 차단, 관측군에서 ABAC를 뺀 차이 | −1.022 (−2.751, +0.668) | −1.192 (−2.423, +0.032) |
| 차단 끔, 관측군에서 차폐군을 뺀 차이 | +0.450 (−1.055, +1.951) | +7.393 (+4.198, +10.456) |

CSV의 mean, lo, hi 열을 소수 셋째 자리로 반올림하면 위 표가 된다. 원 실험 e1378의 contrasts.csv에서 표에 해당하는 여섯 행을 열과 정밀도 그대로 발췌했다. 3절의 한 날짜 예제는 e30 환경을 사용하고 이 표는 e1378의 저장된 분석 결과를 사용한다. [검산용 CSV](e1378-winter-budget.csv)
