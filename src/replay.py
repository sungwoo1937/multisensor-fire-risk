"""저장된 회차를 실시간 프로그램들과 똑같은 코드로 판단해, 브로커에 오갈 메시지를 다시 만든다.

inference.py, safety.py와 같은 클래스를 쓰므로 답이 같다. AI에게 한꺼번에 물어서 훨씬 빠르다.
"""

import pandas as pd

from features import FEATURES
from inference import NodeMonitor
from safety import SafetyNet


class Collector(NodeMonitor):
    """AI에 묻지 않고 물어볼 특징만 모은다."""

    def __init__(self, model, questions):
        super().__init__(model)
        self.questions = questions

    def ask(self, features):
        self.questions.append(features)
        return [0] * len(self.model.classes_)


class Reader(NodeMonitor):
    """미리 받아 둔 AI의 답을 차례로 읽는다."""

    def __init__(self, model, answers):
        super().__init__(model)
        self.answers = answers

    def ask(self, features):
        return next(self.answers)


def replay(run, model, ai_works=True):
    """매초의 [(토픽, 메시지)] 목록을 돌려준다. ai_works가 False면 추론 서비스가 꺼진 것으로 본다."""
    rows = run.to_dict("records")
    first = int(rows[0]["ts"])
    messages = [[] for _ in range(int(run["ts"].max()) - first + 1)]

    if ai_works:
        questions = []
        collectors = {node: Collector(model, questions) for node in run["node"].unique()}
        for row in rows:
            collectors[row["node"]].update(row)
        answers = iter(model.predict_proba(pd.DataFrame(questions)[FEATURES]))
        readers = {node: Reader(model, answers) for node in collectors}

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
