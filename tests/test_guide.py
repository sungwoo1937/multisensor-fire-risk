"""메시지를 받아 구역을 막고 경로를 정하는 과정을 확인한다."""

from guide import BLOCK_HOLD_S, CLEAR_S, Guide

VIA_A = ["B", "A", "exit1"]
VIA_D = ["B", "C", "D", "exit2"]


def risk(value, confidence=0.9, ai_alarm=False):
    return {"risk": value, "confidence": confidence, "rule_alarm": False, "gas_alarm": False, "ai_alarm": ai_alarm}


def route_from_b(guide, now):
    return guide.update(now)[0]["B"]


def test_alarm_blocks_at_once_and_stays_blocked_for_a_while():
    guide = Guide()
    assert route_from_b(guide, 0) == VIA_A
    guide.on_message("risk/A", risk(95, ai_alarm=True), 1)
    assert route_from_b(guide, 1) == VIA_D
    guide.on_message("risk/A", risk(0), 10)
    assert guide.update(10)[1] == ["A"]
    assert guide.update(CLEAR_S)[1] == ["A"]
    assert guide.update(1 + CLEAR_S)[1] == []


def test_short_high_risk_without_alarm_does_not_move_route():
    guide = Guide()
    route_from_b(guide, 0)
    guide.on_message("risk/A", risk(99), 1)
    assert route_from_b(guide, 1) == VIA_A
    guide.on_message("risk/A", risk(10), 3)  # 2초 만에 내려갔다
    assert route_from_b(guide, 1 + BLOCK_HOLD_S) == VIA_A

    guide.on_message("risk/A", risk(99), 20)
    assert guide.update(20 + BLOCK_HOLD_S)[1] == ["A"]


def test_low_confidence_is_ignored():
    guide = Guide()
    for now in range(30):
        guide.on_message("risk/A", risk(80, confidence=0.4), now)
        assert route_from_b(guide, now) == VIA_A


def test_safety_alarm_works_without_inference():
    guide = Guide()
    guide.on_message("alarm/A", {"alarm": True}, 0)
    assert route_from_b(guide, 0) == VIA_D
    # 추론 서비스가 안전하다고 해도, 안전망이 울리는 동안에는 막아 둔다.
    guide.on_message("risk/A", risk(0), 1)
    assert guide.update(500)[1] == ["A"]


def test_lost_sensor_is_not_treated_as_safe():
    guide = Guide()

    def route_from_f(now):
        return guide.update(now)[0]["F"]

    assert route_from_f(0) == ["F", "B", "A", "exit1"]
    guide.on_message("status/A1", {"node": "A1", "state": "offline"}, 1)
    guide.on_message("status/inference", {"node": "inference", "state": "offline"}, 1)
    route_from_f(1)
    assert route_from_f(10) == ["F", "G", "J", "exit3"]
    guide.on_message("status/A1", {"node": "A1", "state": "online"}, 11)
    route_from_f(11)
    # 원래 길이 조금 더 가깝지만 20%보다 작은 차이라서 안내를 다시 바꾸지 않는다.
    assert route_from_f(20) == ["F", "G", "J", "exit3"]


def test_route_changes_again_when_fire_spreads():
    guide = Guide()
    seen = []
    for now, burning in enumerate(["", "D", "DG", "DGB"]):  # 불이 붙은 구역이 하나씩 늘어난다
        for zone in burning:
            guide.on_message(f"alarm/{zone}", {"alarm": True}, now)
        seen.append(guide.update(now)[0]["C"])
    assert seen == [["C", "D", "exit2"], ["C", "G", "J", "exit3"], ["C", "B", "A", "exit1"], None]
