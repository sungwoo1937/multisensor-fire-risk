/* STM32 보드 혼자서 화재와 가스 누출을 판단하는 규칙.
 *
 * src/baseline.py의 LiveRule과 같은 규칙이다. Raspberry Pi, 브로커, 통신이 모두 멈춰도 보드가 부저를 울리게 한다.
 * 메모리를 새로 할당하지 않고(malloc 없음), 표준 헤더 두 개만 쓰므로 어떤 보드에서도 컴파일된다.
 * 숫자를 바꿀 때는 baseline.py와 함께 바꾼다. tests/test_firmware.py가 두 코드의 답이 같은지 확인한다.
 */
#ifndef FIRE_RULE_H
#define FIRE_RULE_H

#include <stdbool.h>
#include <stdint.h>

#define GAS_HISTORY 40 /* 1초에 한 번 잴 때 30초 전의 값까지 담을 수 있는 크기 */

enum { TEMP, HUM, SMOKE_RAW, GAS_RAW, SENSOR_COUNT };

typedef struct {
    float value[SENSOR_COUNT]; /* 온도(C), 습도(%), 연기 ADC, 가스 ADC */
    bool flame;
} Reading;

typedef struct {
    bool ready; /* 기준선이 있어서 판단할 수 있는지 */
    bool fire;
    bool gas;
} Alarm;

typedef struct {
    float baseline[SENSOR_COUNT];
    float saved[SENSOR_COUNT];
    float sum[SENSOR_COUNT]; /* 기준선을 재는 동안의 합 */
    float last_good[2];      /* 마지막으로 제대로 읽은 온도와 습도 */
    uint32_t start_ms, last_ms, fire_off_ms, gas_off_ms, heat_off_ms;
    uint32_t warmup_ms;
    uint32_t gas_ms[GAS_HISTORY];
    float gas_value[GAS_HISTORY];
    uint16_t count;      /* 기준선을 재는 데 쓴 값의 수 */
    uint16_t good_count; /* 그중 온도와 습도를 제대로 읽은 수 */
    uint8_t gas_first, gas_count;
    bool started, judged, has_saved, calibrated, has_temp;
} FireRule;

/* saved: 플래시에 저장해 둔 기준선(값 4개). 처음 설치할 때처럼 없으면 0(NULL).
 * warmup_ms: 전원을 처음 켰을 때 연기와 가스 센서가 데워지기를 기다리는 시간.
 *            워치독이나 소프트웨어 때문에 다시 시작했다면 센서는 이미 따뜻하므로 0을 준다. */
void fire_rule_init(FireRule *rule, const float *saved, uint32_t warmup_ms);

/* 1초에 한 번 부른다. now_ms는 HAL_GetTick()처럼 계속 늘어나는 시각이고, 49.7일마다 0으로 돌아가도 된다.
 * 온도나 습도를 읽지 못했으면 NAN을 넣는다. 그동안은 마지막으로 읽은 값을 쓴다. */
Alarm fire_rule_update(FireRule *rule, uint32_t now_ms, const Reading *reading);

/* 부저를 울릴지 정한다. 보드의 판단과 Raspberry Pi의 대피 방송 중 하나라도 울리면 울린다. */
bool should_sound(Alarm local, bool evacuate_from_pi);

#endif
