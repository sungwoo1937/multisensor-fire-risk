"""저장된 회차를 실시간 프로그램들과 똑같은 코드로 판단해, 브로커에 오갈 메시지를 다시 만든다.

inference.py, safety.py와 같은 클래스를 쓰므로 답이 같다. AI에게 한꺼번에 물어서 훨씬 빠르다.
"""

import numpy as np
import pandas as pd

from cnn import Cnn, make_sequence
from features import FEATURES
from inference import NodeMonitor
from safety import SafetyNet


class Collector(NodeMonitor):
    """AI에 묻지 않고, 물어볼 때마다 본 것(특징, 센서값, 연기가 빠지는 중인지)을 모은다."""

    def __init__(self, views):
        super().__init__(model=None)
        self.views = views

    def ask_model(self):
        self.views.append((self.look(), self.window, self.clearing))
        return "normal", 0.0, 0.0


class Reader(NodeMonitor):
    """모아 둔 것과 미리 받아 둔 AI의 답을 차례로 읽는다."""

    def __init__(self, model, views, answers):
        super().__init__(model)
        self.views, self.answers = views, answers

    def look(self):
        features, _, self.clearing = next(self.views)
        return features

    def ask(self, features):
        return next(self.answers)


def collect_views(run):
    """회차에서 AI가 볼 것을 모두 모은다. 모델과 상관없으므로 여러 모델을 비교할 때 한 번만 하면 된다."""
    views = []
    collectors = {node: Collector(views) for node in run["node"].unique()}
    for row in run.to_dict("records"):
        collectors[row["node"]].update(row)
    return views


def ask_all(model, views):
    """모은 것을 모델에 한꺼번에 묻는다."""
    if isinstance(model, Cnn):
        return model.predict_proba(np.array([make_sequence(*window) for _, window, _ in views]))
    return model.predict_proba(pd.DataFrame([features for features, _, _ in views])[FEATURES])


def replay(run, model, ai_works=True, views=None):
    """매초의 [(토픽, 메시지)] 목록을 돌려준다. ai_works가 False면 추론 서비스가 꺼진 것으로 본다."""
    rows = run.to_dict("records")
    first = int(rows[0]["ts"])
    messages = [[] for _ in range(int(run["ts"].max()) - first + 1)]

    if ai_works:
        views = views or collect_views(run)
        answers, views = iter(ask_all(model, views)), iter(views)
        readers = {node: Reader(model, views, answers) for node in run["node"].unique()}

    net = SafetyNet()
    by_second = {}
    for row in rows:
        by_second.setdefault(int(row["ts"]) - first, []).append(row)
    for t, now in enumerate(messages):
        for row in by_second.get(t, []):
            connected, _ = net.update(row, t)
            if connected:
                now.append((f"status/{row['node']}", {"node": row["node"], "state": "online"}))
            result = readers[row["node"]].update(row) if ai_works else None
            if result:
                now.append((f"risk/{row['zone']}", result))
        for node in net.find_silent(t):
            now.append((f"status/{node}", {"node": node, "state": "offline"}))
        for zone in net.judged_zones():
            kinds = net.zone_alarm(zone)
            now.append((f"alarm/{zone}", {"alarm": bool(kinds), "kinds": kinds, "unusual": net.zone_unusual(zone)}))
    return messages
