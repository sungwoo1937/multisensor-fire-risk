# 실내 화재·연기·가스 위험도 예측 토이 프로젝트

온도, 습도, 연기, 가스, 불꽃 센서값을 함께 보고 구역별 화재 위험도를 예측하는 연습용 프로젝트입니다.
하드웨어 없이 가상 센서 데이터로 만듭니다.

## 목표

> 단순 임계값 방식보다 다중 센서 + AI가 오경보를 줄이고 더 빨리 감지하는가?

이 질문에 숫자로 답하는 비교표를 만드는 것이 최종 목표입니다.

```
가상 센서 ──MQTT──▶ 추론 서비스 ──▶ 구역별 위험도 ──▶ 대피 경로 계산 ──▶ 대시보드
```

## 한계

- 데이터는 직접 만든 시뮬레이터에서 나옵니다. 모델은 시뮬레이터에 넣은 규칙을 다시 배우는 셈이므로, 여기서 나온 점수는 실제 화재 감지 성능이 아닙니다.
- 상황별 센서 변화량은 임의로 정했습니다. 특히 오경보 상황은 센서 하나만 보면 화재와 헷갈리도록 일부러 만들었습니다.
- 실제 성능은 실제 센서로 모은 데이터로 다시 검증해야 합니다.
- 법정 소방설비를 대체하지 않는 보조 시스템을 가정합니다.

## 설치

Python 3.12 이상이 필요합니다. 3.14.7에서 설치를 확인했습니다.

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Homebrew로 설치했는데 `python3.14` 명령을 찾을 수 없으면 첫 줄을 이렇게 바꿉니다.

```bash
"$(brew --prefix python@3.14)/bin/python3.14" -m venv .venv
```

## 실행

가상환경을 켠 상태에서 실행합니다.

```bash
python src/simulator.py   # 가상 센서 데이터를 data/raw/에 저장
python src/evaluate.py    # 임계값 규칙의 오경보와 감지 지연 측정
python src/features.py    # 30초 윈도우의 특징을 뽑아 상황별로 비교
python src/train.py       # 랜덤 포레스트를 학습하고 models/에 저장
python src/train_varied.py   # 조건을 다양하게 섞은 데이터로 다시 학습
python src/route.py       # 상황별 대피 경로 (브로커 없이 실행)
python src/evaluate_gas.py # 가스 누출 규칙의 성적
python src/alarm.py       # 경보를 몇 초 이어질 때 울릴지 비교
python src/compare.py     # 규칙과 AI 비교 (1분쯤 걸림)
python src/anomaly.py     # 배운 적 없는 상황을 찾는 방법 비교 (30초쯤 걸림)
python -m pytest          # 테스트
jupyter notebook notebooks/01_eda.ipynb   # 데이터 살펴보기 노트북 열기
```

## 데모

브로커를 켠 뒤(아래 1번) 명령 하나로 화재 시나리오를 처음부터 끝까지 재생합니다. 1분쯤 걸리고, 브라우저에 대시보드(http://127.0.0.1:8000)가 열립니다.

```bash
python src/demo.py --situation fire --zone A
```

`--situation fire_spread --zone D`로 바꾸면 불이 옆 구역으로 번지면서 대피 경로가 여러 번 바뀝니다. `--situation alcohol`로 바꾸면 오경보 상황에서 안내가 바뀌지 않는 것을 볼 수 있습니다. `--situation sensor_fault`로 바꾸면 AI가 놓치는 가스 센서 고장을 "확인 필요"로 표시하는 것을 볼 수 있습니다. `--zone D`로 바꾸면 막다른 방인 H의 나갈 길이 없어집니다. 모델이 없다면 먼저 `python src/train_varied.py`를 실행합니다.

### 평면도

구역 10개, 출구 3개입니다. 구역 이름, 통로와 거리, 화면의 위치는 모두 [src/floor_plan.py](src/floor_plan.py)에 있습니다. 모양과 거리는 임의로 정한 것입니다.

```
exit1 ─ A 로비 ──── B 북서 복도 ─ C 북동 복도 ─ D 동쪽 홀 ─ exit2
          │             │             │             │
        E 사무실 ── F 남서 복도 ─ G 남동 복도    H 실험실
                        │             │
                    I 조리실 ──── J 뒷문 홀 ─ exit3
```

## 실시간으로 실행 (MQTT)

데모가 켜는 프로그램을 하나씩 직접 켜는 방법입니다. 데모와 동시에 켜지 않습니다.

센서값을 전달하는 MQTT 브로커로 Mosquitto를 씁니다. Docker가 필요합니다. Mac에서 Colima를 쓴다면 먼저 `colima start`로 켭니다.

```bash
# 1. 브로커 켜기 (이 컴퓨터 안에서만 접속 가능)
docker run -d --rm --name fire-mqtt -p 127.0.0.1:1883:1883 -v "$PWD/mosquitto.conf:/mosquitto/config/mosquitto.conf:ro" eclipse-mosquitto:2

# 2. 추론 서비스 켜기 (python src/train_varied.py로 만든 모델이 필요)
python src/inference.py

# 3. 안전망 켜기 (다른 터미널에서). 추론 서비스가 멈춰도 규칙 경보를 울린다
python src/safety.py

# 4. 대피 경로 안내 켜기 (다른 터미널에서). --speed는 아래 publisher와 같은 값으로
python src/guide.py --speed 10

# 5. 구역 A의 화재를 10배 속도로 보내기 (또 다른 터미널에서)
#    --cut-at 260 을 붙이면 260초부터 구역 A의 센서가 끊긴다
python src/publisher.py --situation fire --zone A --speed 10

# 오가는 메시지를 직접 보려면
docker exec -it fire-mqtt mosquitto_sub -t 'risk/#' -t 'alarm/#' -t 'status/#' -t 'route/#' -v

# 대시보드를 함께 보려면
python src/dashboard.py

# 6. 브로커 끄기
docker stop fire-mqtt
```

## 진행 상황

가상 센서 시뮬레이터(Phase 1), 데이터 살펴보기(Phase 2), 임계값 규칙(Phase 3), 랜덤 포레스트(Phase 4)를 마쳤고, 실시간 파이프라인(Phase 6)도 마쳤고, 대피 경로(Phase 7)와 대시보드(Phase 8)까지 만들었습니다. 이상 탐지(Phase 5)는 시험해 보니 단순한 범위 규칙보다 못해서 쓰지 않기로 했고, 대신 범위 규칙을 대시보드의 "확인 필요" 표시로 넣었습니다.
학습과 비교에 쓰는 데이터는 구역 4개(A~D)로 만들고, 실시간 데모는 평면도의 10개 구역을 모두 씁니다.
시뮬레이터는 평소(`normal`), 화재(`fire`), 가스 누출(`gas_leak`), 오경보 상황(`cooking_smoke`, `steam`, `alcohol`, `heat`) 데이터를 만듭니다.
데이터 형식은 [data/README.md](data/README.md), 실험 기록은 [docs/experiments.md](docs/experiments.md)에 있습니다.
전체 계획은 [CLAUDE.md](CLAUDE.md)에 있습니다.

## 결과

시뮬레이터 데이터로 잰 결과이며 실제 화재 감지 성능이 아닙니다.
학습에 쓰지 않은 테스트 회차(화재 6회차, 오경보 상황 24회차)로 비교했습니다.

| 방식 | 화재 F1 | 오경보 회차 | 평균 감지 지연(초) | 판단 시간(ms) |
|---|---|---|---|---|
| 임계값 규칙 (센서 두 개 이상) | 0.820 | 0/24 | 73.7 | 0.0008 |
| 랜덤 포레스트 | 0.990 | 1/24 | 4.3 | 14.8 |
| 다양한 데이터로 학습 | 0.984 | 0/24 | 7.3 | 14.6 |
| **다양한 데이터로 학습 + 15초 이어질 때만 경보** | 0.955 | 0/24 | 21.5 | 14.6 |

기본 조건만 보면 첫 번째 랜덤 포레스트가 가장 좋아 보입니다. 하지만 센서 노이즈가 커지면 결과가 달라집니다.

| 오경보 회차 (평소에 울린 회차) | 노이즈 5배 | 노이즈 8배 |
|---|---|---|
| 임계값 규칙 (센서 두 개 이상) | 7/40 (0/10) | 9/40 (0/10) |
| 랜덤 포레스트 | 40/40 (10/10) | 40/40 (10/10) |
| 다양한 데이터로 학습 | 37/40 (10/10) | 40/40 (10/10) |
| **다양한 데이터로 학습 + 15초 이어질 때만 경보** | 1/40 (0/10) | 13/40 (2/10) |

- 마지막 방식은 노이즈 5배까지는 규칙보다 빠르면서 오경보도 많지 않았습니다.
- 노이즈가 8배로 학습 범위를 크게 벗어나면 AI가 규칙보다 자주 잘못 울렸습니다. 그래서 규칙 경보를 안전망으로 함께 둡니다.

다른 조건의 결과는 [docs/experiments.md](docs/experiments.md)에 있습니다.
