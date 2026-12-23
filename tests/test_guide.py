"""메시지를 받아 구역을 막고 경로를 정하는 과정을 확인한다."""

from guide import BLOCK_HOLD_S, CLEAR_S, ESCAPE_S, Guide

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
    assert guide.update(5000)[1] == ["A"]  # 경보가 멈춰도 사람이 확인할 때까지 열지 않는다
    assert guide.evacuate
    guide.on_message("control/reset", {}, 5001)
    assert guide.update(5001)[1] == [] and not guide.evacuate


def test_reset_does_not_open_a_zone_that_still_rings():
    guide = Guide()
    guide.on_message("alarm/A", {"alarm": True}, 0)
    guide.update(0)
    guide.on_message("control/reset", {}, 10)
    assert guide.update(10)[1] == ["A"]


def test_nobody_is_sent_through_a_burnt_zone():
    guide = Guide()
    guide.on_message("alarm/D", {"alarm": True}, 0)
    guide.update(0)
    guide.on_message("status/D1", {"node": "D1", "state": "offline"}, 60)  # 센서가 탔다
    guide.on_message("alarm/H", {"alarm": True}, 200)  # 막다른 방 H에도 연기가 들어왔다
    routes, _ = guide.update(200)
    assert guide.advice["H"] == "stay" and routes["H"] is None
    guide.on_message("control/reset", {}, 210)  # 경보가 울리는 동안에는 눌러도 달라지지 않는다
    assert guide.update(210)[0]["H"] is None


def test_high_risk_without_alarm_opens_by_itself():
    guide = Guide()
    guide.on_message("risk/A", risk(95), 0)
    guide.update(0)
    assert guide.update(BLOCK_HOLD_S)[1] == ["A"] and not guide.evacuate
    guide.on_message("risk/A", risk(0), 10)
    assert guide.update(10)[1] == ["A"]
    assert guide.update(BLOCK_HOLD_S + CLEAR_S)[1] == []


def test_advice_when_every_way_is_blocked():
    guide = Guide()
    guide.on_message("alarm/D", {"alarm": True}, 0)
    routes, _ = guide.update(0)
    assert guide.advice["H"] == "escape" and routes["H"] == ["H", "D", "exit2"]  # 막 막혔으면 빨리 나간다
    routes, _ = guide.update(ESCAPE_S)
    assert guide.advice["H"] == "stay" and routes["H"] is None  # 늦었으면 문을 닫고 기다린다
    guide.on_message("alarm/H", {"alarm": True}, ESCAPE_S + 1)
    guide.update(ESCAPE_S + 1)
    assert guide.advice["H"] == "escape"  # 방 안도 위험해지면 남아 있을 수 없다
    assert guide.advice["C"] == "go"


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
    for now, burning in [(0, ""), (100, "D"), (300, "DG"), (400, "DGB")]:  # 불이 붙은 구역이 하나씩 늘어난다
        for zone in burning:
            guide.on_message(f"alarm/{zone}", {"alarm": True}, now)
        seen.append(guide.update(now)[0]["C"])
    assert seen == [["C", "D", "exit2"], ["C", "G", "J", "exit3"], ["C", "B", "A", "exit1"],
                    ["C", "B", "A", "exit1"]]
    assert guide.advice["C"] == "escape"  # 모두 막혔지만 B가 막 막혔으므로 빨리 지나간다
    assert guide.update(600)[0]["C"] is None and guide.advice["C"] == "stay"
