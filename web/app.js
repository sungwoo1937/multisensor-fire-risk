// 0.5초마다 서버의 /state를 읽어 평면도, 표, 기록을 다시 그린다.

// 평면도(구역 이름, 위치, 통로)는 서버가 floor_plan.py에서 읽어 보내 준다.
const CELL = { width: 210, height: 200 };  // 평면도 한 칸의 크기
const MARGIN = { x: 75, y: 80 };
const BOX = { width: 144, height: 144 };  // 구역 상자
const EXIT_BOX = { width: 84, height: 54 };
let plan = null;
const LEVELS = {  // 색만으로 구분하지 않도록 기호와 글자를 함께 쓴다.
  safe: "✓ 평소", check: "◆ 확인 필요", caution: "! 주의", danger: "▲ 위험", unknown: "? 확인 불가",
};
const LABELS = {
  normal: "이상 없음", fire: "화재 의심", gas_leak: "가스 누출 의심", cooking_smoke: "조리 연기",
  steam: "스팀", other: "평소와 다름", alcohol: "알코올", heat: "난방 열기", unknown: "AI 판단 없음",
};
const SENSORS = { temp: "온도", hum: "습도", smoke_raw: "연기", gas_raw: "가스" };
const DIRECTIONS = { high: "높음", low: "낮음", fault: "고장 의심" };
const PROGRAMS = { inference: "AI 추론", safety: "안전망", guide: "경로 안내" };

const byId = (id) => document.getElementById(id);
const isExit = (place) => plan.exits.includes(place);
const placeName = (place) => isExit(place) ? plan.names[place] : place;
const fullName = (zone) => `${zone} ${plan.names[zone]}`;
const isTrapped = (zone) => zone.route_known && !zone.route;
const ADVICE = { stay: "문을 닫고 구조를 기다리세요", escape: "연기를 피해 몸을 낮추고 빨리 나가세요" };
const position = (place) => {
  const [column, row] = plan.positions[place];
  return [MARGIN.x + column * CELL.width, MARGIN.y + row * CELL.height];
};
let previous = null;

function svg(tag, attributes, text) {
  const element = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [name, value] of Object.entries(attributes)) element.setAttribute(name, value);
  if (text !== undefined) element.textContent = text;
  return element;
}

function html(tag, text, className) {
  const element = document.createElement(tag);
  if (text !== undefined) element.textContent = text;
  if (className) element.className = className;
  return element;
}

function routeText(zone) {
  if (!zone.route_known) return "안내 없음";
  return zone.route ? zone.route.map(placeName).join(" → ") : ADVICE.stay;
}

// 평소와 다른 센서의 목록. 예: ["온도 낮음", "습도 낮음"]
const unusualList = (zone) =>
  Object.entries(zone.unusual).map(([name, direction]) => `${SENSORS[name]} ${DIRECTIONS[direction]}`);

const showsUnusual = (zone) => ["check", "caution", "unknown"].includes(zone.level) && unusualList(zone).length > 0;

function detailText(zone) {
  if (zone.sensor_lost) return "센서 끊김";
  if (zone.alarms.length) return "경보: " + zone.alarms.join(", ");
  if (zone.blocked) return "사람이 확인할 때까지 통과 금지";
  if (showsUnusual(zone)) return `${unusualList(zone).join(", ")} · AI: ${LABELS[zone.label] ?? "값 없음"}`;
  return zone.label ? LABELS[zone.label] : "위험도 값 없음";
}

// 평면도의 작은 상자에 들어갈 짧은 설명. 자세한 경보 이름은 표에 있다.
function shortText(zone) {
  if (zone.alarms.length && !zone.sensor_lost) return `경보 ${zone.alarms.length}개`;
  if (zone.blocked && !zone.sensor_lost) return "통과 금지";
  if (showsUnusual(zone)) {
    const [first, ...others] = unusualList(zone);
    return others.length ? `${first} 외 ${others.length}` : first;
  }
  return detailText(zone);
}

function drawZone(name, zone) {
  const [x, y] = position(name);
  const left = x - BOX.width / 2, top = y - BOX.height / 2;
  const group = svg("g", { class: `zone ${zone.level}` });
  group.append(
    svg("rect", { x: left, y: top, width: BOX.width, height: BOX.height, rx: 8 }),
    svg("rect", { class: "band", x: left, y: top, width: BOX.width, height: 36, rx: 6 }),
    svg("text", { class: "band-text", x, y: top + 25 }, LEVELS[zone.level]),
    svg("text", { class: "name", x, y: top + 60 }, fullName(name)),
    svg("text", { class: "risk", x, y: top + 97 }, zone.risk === null ? "–" : zone.risk),
    svg("text", { class: "small", x, y: top + 128 }, isTrapped(zone) ? "✕ 문 닫고 대기" : shortText(zone)),
  );
  return group;
}

function drawExit(name) {
  const [x, y] = position(name);
  const group = svg("g", { class: "exit" });
  group.append(svg("rect", { x: x - EXIT_BOX.width / 2, y: y - EXIT_BOX.height / 2, ...EXIT_BOX, rx: 6 }),
               svg("text", { x, y: y + 6 }, placeName(name)));
  return group;
}

// 상자의 가장자리에서 가장자리까지 화살표를 그린다.
function drawArrow(from, to) {
  const [x1, y1] = position(from), [x2, y2] = position(to);
  const dx = Math.sign(x2 - x1), dy = Math.sign(y2 - y1);
  const edge = (place) => {
    const box = isExit(place) ? EXIT_BOX : BOX;
    return (dx ? box.width : box.height) / 2 + 7;
  };
  return svg("line", { class: "arrow", x1: x1 + dx * edge(from), y1: y1 + dy * edge(from),
                       x2: x2 - dx * edge(to), y2: y2 - dy * edge(to) });
}

function drawMap(state) {
  const places = Object.keys(plan.positions).map(position);
  byId("map").setAttribute("viewBox", `0 0 ${Math.max(...places.map(([x]) => x)) + MARGIN.x} ${Math.max(...places.map(([, y]) => y)) + MARGIN.y}`);
  byId("edges").replaceChildren(...state.edges.map(([a, b]) => {
    const [x1, y1] = position(a), [x2, y2] = position(b);
    return svg("line", { class: "edge", x1, y1, x2, y2 });
  }));
  const moving = Object.entries(state.zones).filter(([, zone]) => zone.route);
  byId("arrows").replaceChildren(...moving.map(([name, zone]) => drawArrow(name, zone.route[1])));
  byId("places").replaceChildren(...plan.exits.map(drawExit),
    ...Object.entries(state.zones).map(([name, zone]) => drawZone(name, zone)));
}

function drawTable(state) {
  byId("rows").replaceChildren(...Object.entries(state.zones).map(([name, zone]) => {
    const row = html("tr"), status = html("td");
    status.append(html("span", LEVELS[zone.level], "level"));
    if (zone.level !== "safe") status.append(html("small", detailText(zone)));
    const route = html("td", routeText(zone));
    if (zone.advice === "escape") route.append(html("small", ADVICE.escape));
    row.append(html("td", fullName(name)), status, route);
    return row;
  }));
}

function addLog(text) {
  const item = html("li");
  item.append(html("time", new Date().toLocaleTimeString("ko-KR", { hour12: false })), text);
  byId("log").prepend(item);
  while (byId("log").children.length > 50) byId("log").lastChild.remove();
}

function writeChanges(state) {
  if (previous) {
    for (const [name, zone] of Object.entries(state.zones)) {
      const old = previous.zones[name];
      if (old.level !== zone.level) addLog(`${name}: ${LEVELS[zone.level]} (${detailText(zone)})`);
      if (routeText(old) !== routeText(zone) || old.advice !== zone.advice) {
        addLog(`${name}의 대피 경로: ${routeText(zone)}${zone.advice === "escape" ? " · " + ADVICE.escape : ""}`);
      }
    }
    for (const [name, now] of Object.entries(state.programs)) {
      if (previous.programs[name] !== now) addLog(`${PROGRAMS[name]} ${now === "online" ? "켜짐" : "꺼짐"}`);
    }
  }
  previous = state;
}

function showWarning(text) {
  byId("warning").hidden = !text;
  if (byId("warning").textContent !== text) byId("warning").textContent = text;
}

async function refresh() {
  try {
    const response = await fetch("/state", { signal: AbortSignal.timeout(2000) });
    const state = await response.json();
    plan = { names: state.names, exits: state.exits, positions: state.positions };
    drawMap(state);
    drawTable(state);
    writeChanges(state);
    const stopped = Object.keys(PROGRAMS).filter((name) => state.programs[name] !== "online").map((name) => PROGRAMS[name]);
    byId("programs").textContent = Object.keys(PROGRAMS)
      .map((name) => `${PROGRAMS[name]}: ${state.programs[name] === "online" ? "켜짐" : "꺼짐"}`).join("  ·  ");
    const trapped = Object.keys(state.zones).filter((name) => isTrapped(state.zones[name])).map(fullName);
    byId("reset").hidden = !Object.values(state.zones).some((zone) => zone.blocked);
    showWarning([
      state.evacuate ? "▲ 전체 대피: 화재나 가스 누출 경보가 울렸습니다" : "",
      trapped.length ? `▲ 나갈 길이 없는 구역: ${trapped.join(", ")}` : "",
      stopped.length ? `▲ 멈춘 프로그램: ${stopped.join(", ")}` : "",
    ].filter(Boolean).join("   "));
  } catch (error) {
    showWarning("▲ 서버와 연결이 끊겼습니다. 화면의 값은 지금 상태가 아닙니다.");
  }
  setTimeout(refresh, 500);
}

byId("reset").addEventListener("click", async () => {
  if (!confirm("현장이 안전한 것을 사람이 직접 확인했나요? 막아 둔 구역을 다시 엽니다.")) return;
  const response = await fetch("/reset", { method: "POST", headers: { "X-Reset": "1" } }).catch(() => null);
  addLog(response?.ok ? "현장 확인: 막은 구역을 다시 엶 (경보가 남은 구역은 계속 막힘)" : "초기화 요청이 실패함");
});

for (const [level, text] of Object.entries(LEVELS)) {
  const item = html("li");
  item.append(html("span", undefined, `dot ${level}`), text);
  byId("legend").append(item);
}
refresh();
