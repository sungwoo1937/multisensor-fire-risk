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
python -m pytest          # 테스트
jupyter notebook notebooks/01_eda.ipynb   # 데이터 살펴보기 노트북 열기
```

## 진행 상황

가상 센서 시뮬레이터(Phase 1), 데이터 살펴보기(Phase 2), 임계값 규칙(Phase 3)을 마쳤고, 다음은 랜덤 포레스트(Phase 4)입니다.
시뮬레이터는 구역 4개(A~D)에서 평소(`normal`), 화재(`fire`), 가스 누출(`gas_leak`), 오경보 상황(`cooking_smoke`, `steam`, `alcohol`, `heat`) 데이터를 만듭니다.
데이터 형식은 [data/README.md](data/README.md), 실험 기록은 [docs/experiments.md](docs/experiments.md)에 있습니다.
전체 계획은 [CLAUDE.md](CLAUDE.md)에 있습니다.

## 결과

시뮬레이터 데이터로 잰 중간 결과입니다. AI와의 비교는 Phase 4에서 같은 테스트 회차로 다시 잽니다.

| 임계값 규칙 | 오경보(80회차 중) | 놓친 화재(20회차 중) | 평균 감지 지연(초) |
|---|---|---|---|
| 센서 하나라도 기준을 넘으면 경보 | 60 | 0 | 77.8 |
| 두 개 이상 넘으면 경보 | 1 | 0 | 82.8 |
