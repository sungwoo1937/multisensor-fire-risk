// 0.5초마다 서버의 /state를 읽어 평면도, 표, 기록을 다시 그린다.

const PLACES = {  // 평면도에서의 가운데 위치. 지도(route.py의 EDGES)를 바꾸면 여기도 바꾼다.
  exit1: [70, 130], A: [290, 130], B: [610, 130],
  C: [290, 390], D: [610, 390], exit2: [830, 390],
};
const NAMES = { exit1: "출구 1", exit2: "출구 2" };
const LEVELS = {  // 색만으로 구분하지 않도록 기호와 글자를 함께 쓴다.
  safe: "✓ 평소", caution: "! 주의", danger: "▲ 위험", unknown: "? 확인 불가",
};
const LABELS = {
  normal: "이상 없음", fire: "화재 의심", gas_leak: "가스 누출 의심", cooking_smoke: "조리 연기",
  steam: "스팀", alcohol: "알코올", heat: "난방 열기", unknown: "AI 판단 없음",
};
const PROGRAMS = { inference: "AI 추론", safety: "안전망", guide: "경로 안내" };

const byId = (id) => document.getElementById(id);
const placeName = (place) => NAMES[place] || place;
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
  return zone.route ? zone.route.map(placeName).join(" → ") : "갈 수 있는 길이 없음";
}

function detailText(zone) {
  if (zone.sensor_lost) return "센서 끊김";
  if (zone.alarms.length) return "경보: " + zone.alarms.join(", ");
  return zone.label ? LABELS[zone.label] : "위험도 값 없음";
}

function drawZone(name, zone) {
  const [x, y] = PLACES[name];
  const group = svg("g", { class: `zone ${zone.level}` });
  group.append(
    svg("rect", { x: x - 100, y: y - 75, width: 200, height: 150, rx: 8 }),
    svg("rect", { class: "band", x: x - 100, y: y - 75, width: 200, height: 38, rx: 6 }),
    svg("text", { class: "band-text", x, y: y - 49 }, `${name}  ${LEVELS[zone.level]}`),
    svg("text", { class: "risk", x, y: y + 6 }, zone.risk === null ? "–" : zone.risk),
    svg("text", { class: "small", x, y: y + 28 }, "위험도"),
    svg("text", { class: "small", x, y: y + 56 }, detailText(zone)),
  );
  return group;
}

function drawExit(name) {
  const [x, y] = PLACES[name];
  const group = svg("g", { class: "exit" });
  group.append(svg("rect", { x: x - 45, y: y - 28, width: 90, height: 56, rx: 6 }),
               svg("text", { x, y: y + 6 }, placeName(name)));
  return group;
}

// 상자의 가장자리에서 가장자리까지 화살표를 그린다.
function drawArrow(from, to) {
  const [x1, y1] = PLACES[from], [x2, y2] = PLACES[to];
  const dx = Math.sign(x2 - x1), dy = Math.sign(y2 - y1);
  const edge = (place) => (dx ? (place in NAMES ? 45 : 100) : 75) + 12;
  return svg("line", { class: "arrow", x1: x1 + dx * edge(from), y1: y1 + dy * edge(from),
                       x2: x2 - dx * edge(to), y2: y2 - dy * edge(to) });
}

function drawMap(state) {
  byId("edges").replaceChildren(...state.edges.map(([a, b]) => svg("line", {
    class: "edge", x1: PLACES[a][0], y1: PLACES[a][1], x2: PLACES[b][0], y2: PLACES[b][1] })));
  const moving = Object.entries(state.zones).filter(([, zone]) => zone.route);
  byId("arrows").replaceChildren(...moving.map(([name, zone]) => drawArrow(name, zone.route[1])));
  byId("places").replaceChildren(...Object.keys(NAMES).map(drawExit),
    ...Object.entries(state.zones).map(([name, zone]) => drawZone(name, zone)));
}

function drawTable(state) {
  byId("rows").replaceChildren(...Object.entries(state.zones).map(([name, zone]) => {
    const row = html("tr"), status = html("td", LEVELS[zone.level]);
    status.append(html("small", detailText(zone)));
    row.append(html("td", name), status, html("td", routeText(zone)));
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
      if (routeText(old) !== routeText(zone)) addLog(`${name}의 대피 경로: ${routeText(zone)}`);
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
    drawMap(state);
    drawTable(state);
    writeChanges(state);
    const stopped = Object.keys(PROGRAMS).filter((name) => state.programs[name] !== "online").map((name) => PROGRAMS[name]);
    byId("programs").textContent = Object.keys(PROGRAMS)
      .map((name) => `${PROGRAMS[name]}: ${state.programs[name] === "online" ? "켜짐" : "꺼짐"}`).join("  ·  ");
    showWarning(stopped.length ? `▲ 멈춘 프로그램: ${stopped.join(", ")}` : "");
  } catch (error) {
    showWarning("▲ 서버와 연결이 끊겼습니다. 화면의 값은 지금 상태가 아닙니다.");
  }
  setTimeout(refresh, 500);
}

for (const [level, text] of Object.entries(LEVELS)) {
  const item = html("li");
  item.append(html("span", undefined, `dot ${level}`), text);
  byId("legend").append(item);
}
refresh();
