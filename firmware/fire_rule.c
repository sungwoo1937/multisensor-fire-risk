#include "fire_rule.h"

/* src/baseline.py와 같은 숫자 */
#define CALIBRATION_MS 60000u
#define MIN_CALIBRATION_ROWS 10
#define KEEP_SAVED 250.0f
#define TEMP_RISE 5.0f
#define SMOKE_RISE 500.0f
#define HEAVY_SMOKE 1200.0f
#define FIRE_HOLD_MS 3000u
#define GAS_LEVEL 600.0f
#define GAS_LOOKBACK_MS 30000u
#define GAS_KEEP 0.8f
#define GAS_HOLD_MS 90000u
#define GAS_RAIL 4090.0f
#define ADAPT_ROWS 1800.0f
static const float USUAL_CHANGE[SENSOR_COUNT] = {1.3f, 4.2f, 46.0f, 50.0f};

/* 보드에만 있는 규칙: 연기 센서를 아직 믿을 수 없을 때도 이보다 뜨거우면 울린다. 정온식 열감지기와 비슷한 온도 [가정] */
#define HOT_C 57.0f

static bool is_nan(float x) { return x != x; }
static float distance(float a, float b) { return a > b ? a - b : b - a; }

/* 조건이 hold_ms 동안 이어졌는지. off_ms는 조건을 마지막으로 만족하지 않은 시각이다. */
static bool held(bool on, bool first, uint32_t now_ms, uint32_t *off_ms, uint32_t hold_ms) {
    if (!on || first) *off_ms = now_ms;
    return now_ms - *off_ms >= hold_ms; /* 부호 없는 뺄셈이라 시각이 0으로 돌아가도 맞다 */
}

void fire_rule_init(FireRule *rule, const float *saved, uint32_t warmup_ms) {
    *rule = (FireRule){0};
    rule->warmup_ms = warmup_ms;
    rule->has_saved = saved != 0;
    for (int i = 0; saved && i < SENSOR_COUNT; i++) rule->saved[i] = rule->baseline[i] = saved[i];
}

/* 기준선을 재는 60초가 끝났을 때 한 번 부른다. 믿을 만한 기준선이 없으면 false다. */
static bool finish_calibration(FireRule *rule) {
    if (rule->count < MIN_CALIBRATION_ROWS) return rule->has_saved;
    for (int i = 0; i < SENSOR_COUNT; i++) {
        bool slow_sensor = i == TEMP || i == HUM;
        uint16_t count = slow_sensor ? rule->good_count : rule->count;
        if (count == 0) continue; /* 온도 센서가 한 번도 읽히지 않았다 */
        float measured = rule->sum[i] / count;
        /* 저장한 값과 크게 다르면 이미 연기나 가스가 찬 것이다. */
        if (!slow_sensor && rule->has_saved && distance(measured, rule->saved[i]) > KEEP_SAVED) continue;
        rule->baseline[i] = measured;
    }
    return true;
}

/* 가스가 많은 채로 줄지 않는지. 최근 30초의 값을 고리 모양 배열에 담는다. */
static bool gas_stays(FireRule *rule, uint32_t now_ms, float gas, float gas_rise, float smoke_rise) {
    while (rule->gas_count > 1) { /* 맨 앞에 30초 전(또는 그 직전)의 값이 오게 한다 */
        uint8_t second = (rule->gas_first + 1) % GAS_HISTORY;
        if (now_ms - rule->gas_ms[second] < GAS_LOOKBACK_MS) break;
        rule->gas_first = second;
        rule->gas_count--;
    }
    float past_rise = rule->gas_value[rule->gas_first] - rule->baseline[GAS_RAW];
    return gas_rise >= GAS_LEVEL && gas_rise >= GAS_KEEP * past_rise && gas_rise > smoke_rise && gas < GAS_RAIL;
}

static void remember_gas(FireRule *rule, uint32_t now_ms, float gas) {
    if (rule->gas_count == GAS_HISTORY) { /* 1초보다 자주 부르면 오래된 값부터 버린다 */
        rule->gas_first = (rule->gas_first + 1) % GAS_HISTORY;
        rule->gas_count--;
    }
    uint8_t place = (rule->gas_first + rule->gas_count) % GAS_HISTORY;
    rule->gas_ms[place] = now_ms;
    rule->gas_value[place] = gas;
    rule->gas_count++;
}

Alarm fire_rule_update(FireRule *rule, uint32_t now_ms, const Reading *reading) {
    Alarm alarm = {false, false, false};
    float value[SENSOR_COUNT];
    bool first = !rule->started;
    if (first) {
        rule->started = true;
        rule->start_ms = now_ms;
        rule->heat_off_ms = now_ms;
    }
    rule->last_ms = now_ms;

    for (int i = 0; i < SENSOR_COUNT; i++) value[i] = reading->value[i];
    bool read_ok = !is_nan(value[TEMP]) && !is_nan(value[HUM]);
    if (read_ok) {
        rule->last_good[0] = value[TEMP];
        rule->last_good[1] = value[HUM];
        if (!rule->has_temp && rule->calibrated && !rule->has_saved) { /* 처음 읽힌 온도와 습도를 기준선으로 삼는다 */
            rule->baseline[TEMP] = value[TEMP];
            rule->baseline[HUM] = value[HUM];
        }
        rule->has_temp = true;
    } else {
        value[TEMP] = rule->last_good[0];
        value[HUM] = rule->last_good[1];
    }

    /* 연기 센서가 데워지는 중이거나 기준선이 없어도, 아주 뜨거우면 바로 울린다. */
    bool very_hot = held(rule->has_temp && value[TEMP] >= HOT_C, first, now_ms, &rule->heat_off_ms, FIRE_HOLD_MS);

    if (rule->warmup_ms) { /* 연기와 가스 센서가 데워지기를 기다린다 */
        if (now_ms - rule->start_ms < rule->warmup_ms) {
            alarm.fire = very_hot;
            return alarm;
        }
        rule->warmup_ms = 0;
        rule->start_ms = now_ms; /* 기준선은 이제부터 잰다 */
    }

    remember_gas(rule, now_ms, value[GAS_RAW]);
    if (!rule->calibrated) {
        if (now_ms - rule->start_ms < CALIBRATION_MS) {
            for (int i = 0; i < SENSOR_COUNT; i++) {
                if (i >= SMOKE_RAW || read_ok) rule->sum[i] += value[i];
            }
            rule->count++;
            rule->good_count += read_ok;
            if (!rule->has_saved) {
                alarm.fire = very_hot;
                return alarm;
            }
        } else if (finish_calibration(rule)) {
            rule->calibrated = true;
        } else { /* 값이 너무 적으면 처음부터 다시 잰다 */
            fire_rule_init(rule, 0, 0);
            return fire_rule_update(rule, now_ms, reading);
        }
    }

    float rise[SENSOR_COUNT];
    for (int i = 0; i < SENSOR_COUNT; i++) rise[i] = value[i] - rule->baseline[i];
    if (rule->calibrated) { /* 평소 범위 안에서만 기준선을 아주 천천히 옮긴다 */
        for (int i = 0; i < SENSOR_COUNT; i++) {
            if (distance(value[i], rule->baseline[i]) <= USUAL_CHANGE[i]) rule->baseline[i] += rise[i] / ADAPT_ROWS;
        }
    }

    bool hot = (rule->has_temp && rise[TEMP] >= TEMP_RISE) || reading->flame;
    bool burning = (rise[SMOKE_RAW] >= SMOKE_RISE && hot) || rise[SMOKE_RAW] >= HEAVY_SMOKE;
    bool leaking = gas_stays(rule, now_ms, value[GAS_RAW], rise[GAS_RAW], rise[SMOKE_RAW]);
    alarm.ready = true;
    alarm.fire = held(burning, !rule->judged, now_ms, &rule->fire_off_ms, FIRE_HOLD_MS) || very_hot;
    alarm.gas = held(leaking, !rule->judged, now_ms, &rule->gas_off_ms, GAS_HOLD_MS);
    rule->judged = true;
    return alarm;
}

bool should_sound(Alarm local, bool evacuate_from_pi) {
    return local.fire || local.gas || evacuate_from_pi;
}
