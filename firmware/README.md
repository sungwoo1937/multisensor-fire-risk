# STM32 보드용 경보 규칙

Raspberry Pi, 브로커, 통신이 모두 멈춰도 **센서 보드 혼자 부저를 울리게** 하는 C 코드입니다. Python 안전망(`src/baseline.py`의 `LiveRule`)과 같은 규칙입니다.

- 메모리는 상태 412바이트(이 Mac에서 잼), 코드 약 1.3KB(Cortex-M4용으로 컴파일해서 잼. 나눗셈 같은 기본 함수는 빼고)입니다.
- `tests/test_firmware.py`가 이 코드를 컴파일해서, 같은 센서값에 Python과 같은 답을 내는지 확인합니다.
- **실제 보드에서는 아직 돌려 보지 않았습니다.** 핀, ADC, 통신 코드는 팀 회로가 정해져야 쓸 수 있어 넣지 않았습니다.

## 쓰는 법

아래의 `load_baseline`, `restarted_by_watchdog`, `set_buzzer`, `send_to_pi`와 `WARMUP_MS`는 팀에서 만들 부분입니다.

```c
#include "fire_rule.h"

FireRule rule;
float saved[4];                          /* 플래시에서 읽은 기준선 */
bool has_saved = load_baseline(saved);
bool cold = !restarted_by_watchdog();    /* 전원을 처음 켰는지 */
fire_rule_init(&rule, has_saved ? saved : 0, cold ? WARMUP_MS : 0);

/* 1초마다 */
Reading now = {{temp, hum, smoke_adc, gas_adc}, flame};   /* 온도나 습도를 못 읽었으면 NAN */
Alarm alarm = fire_rule_update(&rule, HAL_GetTick(), &now);
set_buzzer(should_sound(alarm, evacuate_from_pi));        /* 통신보다 먼저 울린다 */
send_to_pi(&now);
```

## 임베디드 담당과 맞출 것

- **순서:** 부저를 먼저 울리고 나서 통신합니다. 통신이 막혀 기다리는 동안 경보가 늦어지면 안 됩니다.
- **온도를 못 읽었을 때:** MQTT 메시지에는 `"temp": null, "hum": null`로 보냅니다. 0이나 옛 값을 보내지 않습니다.
- **예열:** MQ 계열 센서는 전원을 켠 직후의 값을 믿을 수 없습니다. `WARMUP_MS`는 센서 설명서와 실제 측정으로 정합니다. 그동안 연기와 가스는 판단하지 않고, 57℃ 이상이면 울립니다.
- **기준선 저장:** 경보가 없고 평소일 때만 드물게 플래시에 저장합니다. 플래시는 쓰는 횟수에 한계가 있습니다.
- **센서를 바꾸면** 저장한 기준선을 지웁니다. Raspberry Pi 쪽은 `models/baselines.json`을 지우고 안전망과 추론을 다시 켭니다.
- **감도 맞추기:** 센서마다 감도가 다르므로, 설치할 때 같은 자극을 주고 반응을 비교해야 합니다. 감도가 2배면 오경보가 크게 늘었습니다(`docs/experiments.md`).
