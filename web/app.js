// 0.5초마다 서버의 /state를 읽어 평면도, 표, 기록을 다시 그린다.

// 평면도(구역 이름, 위치, 통로)는 서버가 floor_plan.py에서 읽어 보내 준다.
const CELL = { width: 210, height: 232 };  // 평면도 한 칸의 크기
const MARGIN = { x: 75, y: 96 };
const BOX = { width: 144, height: 176 };  // 구역 상자. 아래쪽 두 줄은 사람을 그릴 자리다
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

const PEOPLE = { before: "아직 출발 전", moving: "대피 중", stay: "제자리에서 기다림", down: "쓰러짐", out: "밖으로 나감" };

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
  // 대피 방송이 없으면 위험도만 잠깐 높았던 것이라 저절로 풀린다.
  if (zone.blocked) return zone.evacuate ? "사람이 확인할 때까지 통과 금지" : "위험도가 높았음. 잠시 통과 금지";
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

// 사람 하나를 그릴 자리. 걷는 중이면 두 상자 사이, 아니면 상자 아래쪽에 두 줄로 세운다.
function personSpot(person, id, slot, count) {
  const [x, y] = position(person.place);
  const to = person.state === "out" ? exitNextTo(person.place) : person.going;
  if (to) {
    const [x2, y2] = position(to);
    const dx = Math.sign(x2 - x), dy = Math.sign(y2 - y);
    const begin = (dx ? BOX.width : BOX.height) / 2 + 6;
    const box = isExit(to) ? EXIT_BOX : BOX;
    const end = Math.abs(dx ? x2 - x : y2 - y) - (dx ? box.width : box.height) / 2 - 6;
    const along = begin + (end - begin) * (person.state === "out" ? 1 : person.ratio);
    const side = [-10, 10, -17, 17][id % 4];  // 화살표를 가리지 않게 옆으로 비켜 선다
    return [x + dx * along + dy * side, y + dy * along + dx * side];
  }
  const columns = Math.max(Math.ceil(count / 2), 1);
  const gap = Math.min(13, (BOX.width - 24) / columns);
  return [x + (slot % columns - (columns - 1) / 2) * gap, y + BOX.height / 2 - 28 + Math.floor(slot / columns) * 14];
}

// 예: "구조 필요 1명 (H 실험실 1명)"
function rescueText(state) {
  const places = Object.entries(state.people?.rescue ?? {});
  const total = places.reduce((sum, [, number]) => sum + number, 0);
  return total ? `▲ 구조 필요 ${total}명 (${places.map(([zone, number]) => `${fullName(zone)} ${number}명`).join(", ")})` : "";
}

const exitNextTo = (zone) =>
  plan.edges.filter((edge) => edge.includes(zone)).flat().find(isExit);

function drawPeople(state) {
  const people = state.people?.people ?? [];
  const layer = byId("people");
  if (layer.children.length !== people.length) {  // 요소를 그대로 두고 옮겨야 부드럽게 움직인다
    layer.replaceChildren(...people.map(() => {
      const group = svg("g", {});
      group.append(svg("circle", { r: 5 }), svg("rect", { x: -5, y: -5, width: 10, height: 10 }),
                   svg("path", { d: "M-5 -5 L5 5 M5 -5 L-5 5" }));
      return group;
    }));
  }
  const counts = {}, slots = {};
  const standing = (person) => person.state !== "out" && !person.going;
  for (const person of people) if (standing(person)) counts[person.place] = (counts[person.place] ?? 0) + 1;
  people.forEach((person, id) => {
    const slot = standing(person) ? slots[person.place] = (slots[person.place] ?? -1) + 1 : 0;
    const [x, y] = personSpot(person, id, slot, counts[person.place]);
    layer.children[id].setAttribute("class", `person ${person.state}`);
    layer.children[id].style.transform = `translate(${x}px, ${y}px)`;
  });

  byId("clock").hidden = byId("crowd").hidden = !state.people;
  if (!state.people) return;
  const { t, speed, done, entered } = state.people;
  byId("clock").textContent = `상황 속 시간 ${Math.floor(t / 60)}분 ${t % 60}초 · ${speed === 1 ? "실제 속도" : `${speed}배속 재생`}${done ? " · 재생 끝" : ""}`;
  byId("crowd").replaceChildren(...Object.entries(PEOPLE).map(([kind, text]) => {
    const item = html("li"), number = people.filter((person) => person.state === kind).length;
    item.append(html("span", { before: "○", moving: "●", stay: "■", down: "✕", out: "→" }[kind], "mark"),
                `${text} `, html("b", `${number}명`));
    return item;
  }), html("li", rescueText(state) || "구조가 필요한 사람 없음", rescueText(state) ? "rescue" : ""),
  html("li", `모두 ${people.length}명 · 불이나 짙은 연기 속으로 들어간 사람 ${entered}명`));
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
    plan = { names: state.names, exits: state.exits, positions: state.positions, edges: state.edges };
    drawMap(state);
    drawPeople(state);
    drawTable(state);
    writeChanges(state);
    const stopped = Object.keys(PROGRAMS).filter((name) => state.programs[name] !== "online").map((name) => PROGRAMS[name]);
    byId("programs").textContent = Object.keys(PROGRAMS)
      .map((name) => `${PROGRAMS[name]}: ${state.programs[name] === "online" ? "켜짐" : "꺼짐"}`).join("  ·  ");
    const trapped = Object.keys(state.zones).filter((name) => isTrapped(state.zones[name])).map(fullName);
    byId("reset").hidden = !state.evacuate || !Object.values(state.zones).some((zone) => zone.blocked);
    showWarning([
      state.evacuate ? "▲ 전체 대피: 화재나 가스 누출 경보가 울렸습니다" : "",
      trapped.length ? `▲ 나갈 길이 없는 구역: ${trapped.join(", ")}` : "",
      rescueText(state),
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
