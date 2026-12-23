"""화면에 보여 줄 구역 상태를 제대로 정하는지 확인한다."""

import json
import threading
import time
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

from dashboard import STALE_S, Board, make_handler, need_rescue
from floor_plan import ZONES


def risk(value, ai_alarm=False):
    return {"risk": value, "label": "fire", "rule_alarm": False, "gas_alarm": False, "ai_alarm": ai_alarm}


@pytest.mark.parametrize("value, level", [(5, "safe"), (30, "caution"), (89, "caution"), (90, "danger")])
def test_level_follows_risk(value, level):
    board = Board()
    board.on_message("risk/A", risk(value), now=0)
    assert board.zone_view("A", now=1)["level"] == level


def test_missing_value_is_not_shown_as_safe():
    board = Board()
    assert board.zone_view("A", now=0)["level"] == "unknown"
    board.on_message("risk/A", risk(0), now=0)
    late = board.zone_view("A", now=STALE_S + 1)
    assert late["level"] == "unknown" and late["risk"] is None

    board.on_message("risk/A", risk(0), now=10)
    board.on_message("status/A1", {"state": "offline"}, now=10)
    assert board.zone_view("A", now=10)["level"] == "unknown"


def test_alarm_stays_when_inference_stops():
    board = Board()
    board.on_message("risk/A", risk(95, ai_alarm=True), now=0)
    view = board.zone_view("A", now=100)
    assert view["level"] == "danger" and view["alarms"] == ["AI"] and view["risk"] is None


def test_safety_alarm_is_shown_without_inference():
    board = Board()
    board.on_message("alarm/A", {"ts": time.time(), "kinds": ["gas"]}, now=0)
    assert board.zone_view("A", now=0)["level"] == "danger"
    assert board.zone_view("B", now=0)["level"] == "unknown"


def test_unusual_sensor_asks_for_check():
    board = Board()
    alarm = {"ts": time.time(), "kinds": [], "unusual": {"gas_raw": "low"}}
    board.on_message("alarm/A", alarm, now=0)
    assert board.zone_view("A", now=0)["level"] == "unknown"  # 위험도가 없으면 확인 불가가 먼저다
    assert board.zone_view("A", now=0)["unusual"] == {"gas_raw": "low"}  # 그래도 어떤 센서인지는 보여 준다
    for value, level in [(0, "check"), (40, "caution"), (95, "danger")]:
        board.on_message("risk/A", risk(value), now=0)
        assert board.zone_view("A", now=0)["level"] == level

    # 안전망이 멈춰 오래된 표시는 버린다.
    board.on_message("risk/A", risk(0), now=10)
    assert board.zone_view("A", now=10)["level"] == "safe"


def test_old_retained_alarm_is_dropped():
    board = Board()
    board.on_message("alarm/A", {"ts": time.time() - 60, "kinds": ["fire"]}, now=0, retained=True)
    assert board.zone_view("A", now=0)["alarms"] == []


def test_no_way_out_differs_from_no_guide():
    board = Board()
    assert not board.zone_view("B", now=0)["route_known"]
    board.on_message("route/B", {"ts": time.time(), "route": None}, now=0)
    view = board.zone_view("B", now=0)
    assert view["route_known"] and view["route"] is None


def test_blocked_zone_is_not_shown_as_safe():
    board = Board()
    board.on_message("risk/A", risk(0), now=0)
    board.on_message("route/A", {"ts": time.time(), "route": ["A", "exit1"], "advice": "go",
                                 "blocked": True, "evacuate": True}, now=0)
    assert board.zone_view("A", now=0)["level"] == "caution"
    assert board.view(0)["evacuate"] and not board.view(STALE_S + 1)["evacuate"]


def test_reset_needs_our_own_page():
    calls = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(Board(), lambda: calls.append(1)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}/reset"
    try:
        for headers in ({}, {"X-Reset": "1", "Host": "evil.example"}):
            with pytest.raises(urllib.error.HTTPError):
                urllib.request.urlopen(urllib.request.Request(url, method="POST", headers=headers))
        assert not calls
        urllib.request.urlopen(urllib.request.Request(url, method="POST", headers={"X-Reset": "1"}))
        assert calls == [1]
    finally:
        server.shutdown()
        server.server_close()


def test_server_sends_only_listed_files():
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(Board()))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}"
    try:
        assert set(json.load(urllib.request.urlopen(url + "/state"))["zones"]) == set(ZONES)
        assert "<html" in urllib.request.urlopen(url + "/").read().decode()
        with pytest.raises(urllib.error.HTTPError):
            urllib.request.urlopen(url + "/../CLAUDE.md")
    finally:
        server.shutdown()
        server.server_close()


def test_people_disappear_if_demo_breaks_but_stay_after_it_ends():
    board = Board()
    assert board.view(0)["people"] is None
    board.on_message("demo/people", {"done": False, "people": []}, now=0)
    assert board.view(1)["people"] is not None and board.view(STALE_S + 1)["people"] is None
    board.on_message("demo/people", {"done": True, "people": []}, now=0)
    assert board.view(100)["people"] is not None


@pytest.mark.parametrize("evacuate", [True, False])
def test_blocked_zone_tells_if_evacuating(evacuate):
    board = Board()
    board.on_message("risk/A", risk(5), now=0)
    board.on_message("route/A", {"ts": time.time(), "route": ["A", "exit1"], "blocked": True, "evacuate": evacuate}, now=0)
    view = board.zone_view("A", now=0)
    assert view["blocked"] and view["evacuate"] is evacuate and view["level"] == "caution"


def test_people_who_cannot_leave_need_rescue():
    def person(place, state):
        return {"place": place, "going": None, "ratio": 0, "state": state}

    people = [person("H", "stay"), person("H", "down"), person("C", "moving"), person("D", "out"), person("E", "before")]
    assert need_rescue({"people": people, "done": False}, evacuate=True) == {"H": 2}
    assert need_rescue({"people": people, "done": True}, evacuate=True) == {"H": 2, "C": 1, "E": 1}
    assert need_rescue({"people": people, "done": True}, evacuate=False) == {"H": 1}  # 대피 상황이 아니면 쓰러진 사람만
