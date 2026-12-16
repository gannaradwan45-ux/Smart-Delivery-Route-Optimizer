"""
It starts a tiny local server and opens the map in your browser.
Press Ctrl+C in the terminal to stop it.
"""

import math
import json
import heapq
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


# ==========================================
# 1. DELIVERY NETWORK
# ==========================================

graph = {
    'A': {'B': 5, 'C': 8},
    'B': {'A': 5, 'C': 3, 'D': 6},
    'C': {'A': 8, 'B': 3, 'D': 4, 'E': 7},
    'D': {'B': 6, 'C': 4, 'E': 2},
    'E': {'C': 7, 'D': 2}
}

locations = {
    'A': (0, 0),
    'B': (3, 4),
    'C': (5, 2),
    'D': (7, 5),
    'E': (9, 4)
}

names = {
    'A': 'Pinkville',
    'B': 'Location 1',
    'C': 'Location 2',
    'D': 'Location 3',
    'E': 'Location 4'
}


# ==========================================
# 2. BFS ALGORITHM
# ==========================================

def bfs(start, goal):
    queue = [[start]]
    visited = set()

    while queue:
        path = queue.pop(0)
        node = path[-1]

        if node == goal:
            return path

        if node not in visited:
            visited.add(node)
            for neighbor in graph[node]:
                if neighbor not in visited:
                    queue.append(path + [neighbor])

    return None


# ==========================================
# 3. UCS ALGORITHM
# ==========================================

def ucs(start, goal):
    queue = [(0, [start])]
    visited = set()

    while queue:
        cost, path = heapq.heappop(queue)
        node = path[-1]

        if node == goal:
            return path, cost

        if node not in visited:
            visited.add(node)
            for neighbor, distance in graph[node].items():
                if neighbor not in visited:
                    heapq.heappush(queue, (cost + distance, path + [neighbor]))

    return None, float('inf')


# ==========================================
# 4. A* ALGORITHM
# ==========================================

def heuristic(node, goal):
    x1, y1 = locations[node]
    x2, y2 = locations[goal]
    return math.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)


def astar(start, goal):
    queue = [(heuristic(start, goal), 0, [start])]
    visited = set()

    while queue:
        f, cost, path = heapq.heappop(queue)
        node = path[-1]

        if node == goal:
            return path, cost

        if node not in visited:
            visited.add(node)
            for neighbor, distance in graph[node].items():
                if neighbor not in visited:
                    new_cost = cost + distance
                    new_f = new_cost + heuristic(neighbor, goal)
                    heapq.heappush(queue, (new_f, new_cost, path + [neighbor]))

    return None, float('inf')


# ==========================================
# 5. MACHINE LEARNING - DELIVERY TIME
# ==========================================

def train_model():
    # Distance, Traffic (0=Low, 1=Medium, 2=High), Weather (0=Clear, 1=Rainy)
    X = [
        [2, 0, 0], [5, 0, 0], [8, 1, 0], [10, 1, 0],
        [12, 2, 1], [15, 2, 0], [20, 1, 1], [25, 2, 1],
        [7, 0, 1], [18, 1, 0], [30, 2, 0], [22, 0, 0]
    ]
    # Actual delivery time in minutes
    y = [8, 15, 25, 30, 45, 48, 55, 75, 23, 50, 85, 55]

    # Linear regression in pure Python (least squares, no libraries).
    # Solves (A^T A) w = A^T y, where A has a leading 1 for the intercept.
    A = [[1] + row for row in X]
    n = len(A[0])

    # Build the augmented matrix [A^T A | A^T y]
    M = []
    for i in range(n):
        row = [sum(A[k][i] * A[k][j] for k in range(len(A))) for j in range(n)]
        row.append(sum(A[k][i] * y[k] for k in range(len(A))))
        M.append(row)

    # Gauss-Jordan elimination
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(M[r][col]))
        M[col], M[pivot] = M[pivot], M[col]
        p = M[col][col]
        M[col] = [v / p for v in M[col]]
        for r in range(n):
            if r != col:
                factor = M[r][col]
                M[r] = [a - factor * b for a, b in zip(M[r], M[col])]

    return [M[i][n] for i in range(n)]   # [intercept, w_distance, w_traffic, w_weather]


model = train_model()


def predict_delivery_time(distance, traffic, weather):
    features = [1, distance, traffic, weather]
    prediction = sum(w * f for w, f in zip(model, features))
    return max(0, prediction)


# ==========================================
# 6. ROUTE COST CALCULATION
# ==========================================

def calculate_distance(path):
    total = 0
    for i in range(len(path) - 1):
        total += graph[path[i]][path[i + 1]]
    return total


def calculate_cost(distance):
    cost_per_km = 0.5
    return distance * cost_per_km


def find_path(algo, start, goal):
    """Run the chosen algorithm: 'BFS', 'UCS' or 'A*'."""
    if algo == 'BFS':
        path = bfs(start, goal)
        if path is None:
            return None, float('inf')
        return path, calculate_distance(path)
    if algo == 'UCS':
        return ucs(start, goal)
    return astar(start, goal)


# ==========================================
# 7. DELIVERY ROUTE OPTIMIZATION (ONE CAR)
# ==========================================

def optimize_deliveries(start, deliveries, algo='UCS'):
    current = start
    remaining = list(deliveries)
    optimized_route = [start]
    total_distance = 0

    while remaining:
        best_location = None
        best_distance = float('inf')

        # pick the nearest next stop
        for destination in remaining:
            path, distance = ucs(current, destination)
            if distance < best_distance:
                best_distance = distance
                best_location = destination

        if best_location is None:
            break

        # drive there using the algorithm the user picked
        path, distance = find_path(algo, current, best_location)
        optimized_route.extend(path[1:])
        total_distance += distance

        current = best_location
        remaining.remove(best_location)

    return optimized_route, total_distance


def plan(start, stops, algo, traffic, weather):
    """Everything the GUI needs for one request."""
    if algo not in ('BFS', 'UCS', 'A*'):
        raise ValueError("Invalid algorithm")
    if traffic not in (0, 1, 2) or weather not in (0, 1):
        raise ValueError("Invalid traffic or weather")
    if start not in graph:
        raise ValueError("Invalid start point")
    if any(s not in graph or s == start for s in stops) or len(set(stops)) != len(stops):
        raise ValueError("Invalid stops")

    if not stops:
        return {"route": [], "distance": 0, "time": 0, "cost": 0}

    route, distance = optimize_deliveries(start, stops, algo)
    return {
        "route": route,
        "distance": distance,
        "time": round(predict_delivery_time(distance, traffic, weather), 1),
        "cost": round(calculate_cost(distance), 2),
    }


# ==========================================
# 8. THE GUI (runs in your browser)
# ==========================================

PAGE = r'''<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Smart Delivery Optimizer</title>
<style>
  :root{
    --bg:#FFF0F6; --light:#FFE3EE; --mid:#FFC2DB; --hot:#FF4F9A;
    --dark:#C2185B; --text:#5A1A3A; --soft:#B07A93; --mint:#7ED9A6;
  }
  *{box-sizing:border-box}
  body{margin:0;font-family:"Segoe UI",system-ui,sans-serif;background:var(--bg);color:var(--text);
       display:flex;gap:16px;padding:16px;min-height:100vh;align-items:flex-start;justify-content:center;flex-wrap:wrap}
  .map{background:#fff;border-radius:22px;box-shadow:0 8px 30px rgba(194,24,91,.15);overflow:hidden;
       flex:1 1 560px;max-width:900px}
  svg{display:block;width:100%;height:auto;background:var(--bg)}
  .panel{background:#fff;border-radius:22px;box-shadow:0 8px 30px rgba(194,24,91,.15);
         padding:20px;width:320px;flex:0 0 auto}
  h1{margin:0;font-size:22px;color:var(--dark)}
  .sub{color:var(--soft);font-size:13px;margin:2px 0 6px}
  .label{font-size:11px;font-weight:700;letter-spacing:.08em;color:var(--soft);margin:16px 0 6px}
  .row{display:flex;gap:6px;flex-wrap:wrap}
  .chip{border:0;background:var(--light);color:var(--dark);font:600 13px "Segoe UI",sans-serif;
        padding:9px 13px;border-radius:999px;cursor:pointer;transition:.15s}
  .chip:hover{background:var(--mid);transform:translateY(-1px)}
  .chip.on{background:var(--hot);color:#fff;box-shadow:0 4px 12px rgba(255,79,154,.4)}
  .card{background:var(--light);border-radius:16px;padding:14px;margin:18px 0 10px}
  .route{font-weight:700;font-size:14px;margin-bottom:10px;word-break:break-word}
  .stats{display:flex;justify-content:space-between}
  .stats small{display:block;color:var(--soft);font-size:11px}
  .stats b{font-size:18px;color:var(--dark)}
  .status{min-height:38px;color:var(--dark);font-size:14px}
  .big{width:100%;border:0;border-radius:14px;padding:14px;font:700 15px "Segoe UI",sans-serif;
       cursor:pointer;color:#fff;background:var(--hot);margin-top:8px;transition:.15s;
       box-shadow:0 6px 16px rgba(255,79,154,.35)}
  .big:hover{background:var(--dark);transform:translateY(-1px)}
  .big.alt{background:var(--mid);color:var(--dark);box-shadow:none}
  .big.alt:hover{background:var(--hot);color:#fff}
  .pin{cursor:pointer}
  .pin .main{transition:transform .15s;transform-box:fill-box;transform-origin:center}
  .pin:hover .main{transform:scale(1.18)}
  .busy .pin{cursor:default}
  @keyframes pulse{0%,100%{opacity:.35}50%{opacity:.9}}
  .halo{animation:pulse 1.6s infinite}
</style>
</head>
<body>

<div class="map"><svg id="svg" viewBox="0 0 800 640"></svg></div>

<div class="panel">
  <h1>🚚 Smart Delivery</h1>
  <div class="sub">Pick a start point, then tap pins to add stops</div>

  <div class="label">START POINT</div>
  <div class="row" id="startRow"></div>

  <div class="label">ROUTE FINDER</div>
  <div class="row" id="algoRow"></div>

  <div class="label">TRAFFIC</div>
  <div class="row" id="trafficRow"></div>

  <div class="label">WEATHER</div>
  <div class="row" id="weatherRow"></div>

  <div class="card">
    <div class="route" id="routeTxt">No stops yet 📍</div>
    <div class="stats">
      <div><small>Distance</small><b id="dist">-</b></div>
      <div><small>ETA</small><b id="eta">-</b></div>
      <div><small>Cost</small><b id="cost">-</b></div>
    </div>
  </div>
  <div class="status" id="status">Tap a pin to add your first stop.</div>

  <button class="big" id="startBtn">▶  Start Delivery</button>
  <button class="big alt" id="resetBtn">↺  Reset</button>
</div>

<script>
const DATA = __DATA__;
const GRAPH = DATA.graph, LOC = DATA.locations, NAMES = DATA.names;
const W = 800, H = 640, NS = "http://www.w3.org/2000/svg";

let start = "A", algo = "UCS", traffic = 1, weather = 0;
let stops = [], route = [], delivered = new Set();
let animating = false, raf = null;

const svg = document.getElementById("svg");
const $ = id => document.getElementById(id);

function P(n){
  const [x, y] = LOC[n];
  return [80 + x * (W - 160) / 9, H - 90 - y * (H - 190) / 5];
}
function el(name, attrs, parent){
  const e = document.createElementNS(NS, name);
  for (const k in attrs) e.setAttribute(k, attrs[k]);
  if (parent) parent.appendChild(e);
  return e;
}

/* ---------- layers ---------- */
const gBg = el("g", {}, svg), gRoute = el("g", {}, svg), gTrail = el("g", {}, svg),
      gPins = el("g", {}, svg), gCar = el("g", {}, svg);

/* ---------- static map + Rose Park (HIGH-LEFT) + Blush Lake (LOW-RIGHT) ---------- */
(function drawMap(){
  let seed = 7;
  const rnd = () => (seed = (seed * 9301 + 49297) % 233280) / 233280;
  const colors = ["#FFE3EE", "#FFD6E7", "#F9E1F0", "#E4F6EA"];
  for (let i = 0; i < 28; i++){
    el("rect", {x: 10 + rnd() * (W - 100), y: 10 + rnd() * (H - 80),
      width: 40 + rnd() * 60, height: 30 + rnd() * 50, rx: 10,
      fill: colors[Math.floor(rnd() * 4)]}, gBg);
  }

  /* Node bounding box */
  const nodePts = Object.keys(GRAPH).map(n => P(n));
  const minNX = Math.min(...nodePts.map(p => p[0]));
  const maxNX = Math.max(...nodePts.map(p => p[0]));
  const minNY = Math.min(...nodePts.map(p => p[1])); // top of nodes (smaller y)
  const maxNY = Math.max(...nodePts.map(p => p[1])); // bottom of nodes (larger y)
  const midY  = (minNY + maxNY) / 2;

  /* ----- 🌹 ROSE PARK — pushed HIGHER on the LEFT ----- */
  const parkW = Math.max(110, minNX - 95);
  const parkH = 200;
  const parkX = Math.max(14, minNX - parkW - 26);
  // Anchor near the TOP of the node cluster instead of centered
  const parkY = Math.max(14, minNY - 55);

  el("rect", {x: parkX, y: parkY, width: parkW, height: parkH, rx: 22,
    fill: "#E4F6EA", stroke: "#7ED9A6", "stroke-width": 2.5}, gBg);

  const treePositions = [
    [0.20, 0.18], [0.58, 0.22], [0.82, 0.16],
    [0.26, 0.52], [0.62, 0.50], [0.82, 0.48],
    [0.36, 0.80], [0.70, 0.78]
  ];
  treePositions.forEach(([fx, fy]) => {
    const tx = parkX + parkW * fx;
    const ty = parkY + parkH * fy;
    el("circle", {cx: tx, cy: ty, r: 11, fill: "#7ED9A6"}, gBg);
    el("circle", {cx: tx - 4, cy: ty - 3, r: 7, fill: "#A8E8C3"}, gBg);
    el("rect", {x: tx - 2, y: ty + 7, width: 4, height: 9, rx: 1, fill: "#9C6B7E"}, gBg);
  });
  el("ellipse", {cx: parkX + parkW * 0.5, cy: parkY + parkH * 0.62,
    rx: parkW * 0.22, ry: 13, fill: "#FFD6E7"}, gBg);

  const parkLbl = el("text", {x: parkX + parkW / 2, y: parkY + parkH - 12,
    "text-anchor": "middle", "font-size": 13, "font-weight": 800,
    fill: "#3E8A64"}, gBg);
  parkLbl.textContent = "🌹 Rose Park";

  /* ----- 💗 BLUSH LAKE — pushed LOWER on the RIGHT ----- */
  const lakeW = Math.max(110, W - maxNX - 95);
  const lakeH = 200;
  const lakeX = Math.min(W - lakeW - 14, maxNX + 26);
  // Anchor near the BOTTOM of the node cluster instead of centered
  const lakeY = Math.min(H - lakeH - 14, maxNY - lakeH + 55);

  el("ellipse", {
    cx: lakeX + lakeW / 2, cy: lakeY + lakeH / 2,
    rx: lakeW / 2, ry: lakeH / 2,
    fill: "#FFD6E7", stroke: "#FF8FB8", "stroke-width": 2.5
  }, gBg);
  el("ellipse", {
    cx: lakeX + lakeW / 2 - 16, cy: lakeY + lakeH / 2 - 22,
    rx: lakeW * 0.28, ry: lakeH * 0.22, fill: "#FFE3EE"
  }, gBg);

  [[-26, 18], [22, -10], [6, 40]].forEach(([dx, dy]) => {
    const rx = lakeX + lakeW / 2 + dx;
    const ry = lakeY + lakeH / 2 + dy;
    el("path", {
      d: `M ${rx - 14} ${ry} q 14 -7 28 0`,
      fill: "none", stroke: "#FF8FB8", "stroke-width": 2.5, "stroke-linecap": "round"
    }, gBg);
  });

  const bx = lakeX + lakeW / 2 + 14;
  const by = lakeY + lakeH / 2 - 30;
  el("polygon", {
    points: `${bx-10},${by} ${bx+10},${by} ${bx+6},${by+7} ${bx-6},${by+7}`,
    fill: "#FF4F9A"
  }, gBg);
  el("polygon", {
    points: `${bx},${by-2} ${bx},${by-22} ${bx+10},${by-4}`,
    fill: "#fff", stroke: "#FF4F9A", "stroke-width": 1.5
  }, gBg);

  const lakeLbl = el("text", {x: lakeX + lakeW / 2, y: lakeY + lakeH - 12,
    "text-anchor": "middle", "font-size": 13, "font-weight": 800,
    fill: "#C2185B"}, gBg);
  lakeLbl.textContent = "💗 Blush Lake";

  /* ----- roads ----- */
  const done = new Set();
  for (const a in GRAPH) for (const b in GRAPH[a]){
    if (done.has(b + a)) continue;
    done.add(a + b);
    const [x1, y1] = P(a), [x2, y2] = P(b);
    el("line", {x1, y1, x2, y2, stroke: "#F2B6CF", "stroke-width": 20, "stroke-linecap": "round"}, gBg);
    el("line", {x1, y1, x2, y2, stroke: "#fff", "stroke-width": 14, "stroke-linecap": "round"}, gBg);
  }
  done.clear();
  for (const a in GRAPH) for (const b in GRAPH[a]){
    if (done.has(b + a)) continue;
    done.add(a + b);
    const [x1, y1] = P(a), [x2, y2] = P(b), mx = (x1 + x2) / 2, my = (y1 + y2) / 2;
    el("rect", {x: mx - 26, y: my - 12, width: 52, height: 24, rx: 12, fill: "#fff", stroke: "#FFC2DB"}, gBg);
    const t = el("text", {x: mx, y: my + 4, "text-anchor": "middle", "font-size": 12,
      "font-weight": 700, fill: "#C2185B"}, gBg);
    t.textContent = GRAPH[a][b] + " km";
  }
})();

/* ---------- dynamic drawing ---------- */
function stopOrder(){
  const seen = [];
  route.forEach(n => { if (stops.includes(n) && !seen.includes(n)) seen.push(n); });
  return seen;
}

function drawRoute(){
  gRoute.innerHTML = "";
  if (route.length > 1){
    const pts = route.map(n => P(n).join(",")).join(" ");
    el("polyline", {points: pts, fill: "none", stroke: "#FF9CC8", "stroke-width": 8,
      "stroke-dasharray": "10 10", "stroke-linecap": "round", "stroke-linejoin": "round"}, gRoute);
  }
}

function drawPins(){
  gPins.innerHTML = "";
  const order = stopOrder();
  for (const n in GRAPH){
    const [x, y] = P(n);
    const g = el("g", {class: "pin"}, gPins);
    g.addEventListener("click", () => toggleStop(n));

    let fill = "#fff", stroke = "#FF4F9A", tc = "#C2185B", sym = n;
    if (n === start){ fill = "#C2185B"; stroke = "#fff"; tc = "#fff"; sym = "🏠"; }
    else if (delivered.has(n)){ fill = "#7ED9A6"; stroke = "#fff"; tc = "#fff"; sym = "✓"; }
    else if (stops.includes(n)){ fill = "#FF4F9A"; stroke = "#fff"; tc = "#fff"; }

    if (stops.includes(n) && !delivered.has(n))
      el("circle", {cx: x, cy: y, r: 34, fill: "#FF4F9A", class: "halo"}, g);
    el("circle", {cx: x + 3, cy: y + 7, r: 22, fill: "#E7B5CB"}, g);
    const main = el("g", {class: "main"}, g);
    el("circle", {cx: x, cy: y, r: 22, fill, stroke, "stroke-width": 3.5}, main);
    const t = el("text", {x, y: y + 6, "text-anchor": "middle", "font-size": 18,
      "font-weight": 700, fill: tc}, main);
    t.textContent = sym;
    const lb = el("text", {x, y: y + 42, "text-anchor": "middle", "font-size": 13,
      "font-weight": 700, fill: "#5A1A3A"}, g);
    lb.textContent = NAMES[n];

    const idx = order.indexOf(n);
    if (idx >= 0 && !delivered.has(n)){
      el("circle", {cx: x + 22, cy: y - 22, r: 11, fill: "#fff", stroke: "#FF4F9A", "stroke-width": 2}, g);
      const b = el("text", {x: x + 22, y: y - 17, "text-anchor": "middle", "font-size": 13,
        "font-weight": 700, fill: "#C2185B"}, g);
      b.textContent = idx + 1;
    }
  }
}

function setCar(x, y, angle){
  gCar.innerHTML = "";
  const g = el("g", {transform: `translate(${x} ${y}) rotate(${angle * 180 / Math.PI})`}, gCar);
  el("rect", {x: -19, y: -11, width: 38, height: 22, rx: 7, fill: "#FF4F9A", stroke: "#fff", "stroke-width": 3}, g);
  el("rect", {x: -7, y: -8, width: 14, height: 16, rx: 3, fill: "#C2185B"}, g);
  el("rect", {x: 8, y: -7, width: 7, height: 14, rx: 2, fill: "#FFE3EE"}, g);
  el("circle", {cx: 17, cy: -7, r: 2.5, fill: "#fff"}, g);
  el("circle", {cx: 17, cy: 7, r: 2.5, fill: "#fff"}, g);
}

/* ---------- talking to Python ---------- */
async function refresh(){
  gTrail.innerHTML = ""; gCar.innerHTML = "";
  const res = await fetch("/api/route", {
    method: "POST", headers: {"Content-Type": "application/json"},
    body: JSON.stringify({start, stops, algo, traffic, weather})
  });
  const d = await res.json();
  route = d.route || [];
  if (stops.length){
    $("routeTxt").textContent = "Route: " + route.join(" → ");
    $("dist").textContent = d.distance + " km";
    $("eta").textContent = Math.round(d.time) + " min";
    $("cost").textContent = "$" + d.cost.toFixed(2);
    $("status").textContent = stops.length + " stop(s) selected. Press Start!";
  } else {
    $("routeTxt").textContent = "No stops yet 📍";
    $("dist").textContent = $("eta").textContent = $("cost").textContent = "-";
    $("status").textContent = "Tap a pin to add your first stop.";
  }
  drawRoute(); drawPins();
}

function toggleStop(n){
  if (animating || n === start) return;
  const i = stops.indexOf(n);
  if (i >= 0) stops.splice(i, 1); else stops.push(n);
  delivered.clear();
  refresh();
}

/* ---------- chips ---------- */
function makeChips(rowId, items, getter, setter){
  const row = $(rowId);
  items.forEach(([text, value]) => {
    const b = document.createElement("button");
    b.className = "chip"; b.textContent = text;
    b.onclick = () => { if (animating) return; setter(value); paint(); refresh(); };
    b._v = value; row.appendChild(b);
  });
  const paint = () => [...row.children].forEach(c => c.classList.toggle("on", c._v === getter()));
  paint();
}
makeChips("startRow", Object.keys(NAMES).map(n => [n + " · " + NAMES[n], n]), () => start,
  v => { start = v; stops = stops.filter(s => s !== v); delivered.clear(); });
makeChips("algoRow", [["BFS","BFS"],["UCS","UCS"],["A*","A*"]], () => algo, v => algo = v);
makeChips("trafficRow", [["🟢 Low",0],["🟡 Medium",1],["🔴 High",2]], () => traffic, v => traffic = v);
makeChips("weatherRow", [["☀️ Clear",0],["🌧️ Rainy",1]], () => weather, v => weather = v);

/* ---------- animation ---------- */
function startDelivery(){
  if (animating) return;
  if (!stops.length){ $("status").textContent = "Add at least one stop first 💗"; return; }
  delivered.clear(); drawPins();
  animating = true; document.body.classList.add("busy");
  $("status").textContent = "Car is on the way... 🚚";

  const pts = route.map(P);
  let seg = 0, d = 0, pause = 0, last = null;
  const SPEED = 170; // pixels per second

  function frame(ts){
    if (last === null) last = ts;
    const dt = Math.min(50, ts - last); last = ts;

    if (pause > 0){ pause -= dt; raf = requestAnimationFrame(frame); return; }

    if (seg >= pts.length - 1){
      animating = false; document.body.classList.remove("busy");
      $("status").textContent = "All deliveries complete! 🎉";
      return;
    }

    const [x1, y1] = pts[seg], [x2, y2] = pts[seg + 1];
    const len = Math.hypot(x2 - x1, y2 - y1);
    d += SPEED * dt / 1000;
    const t = Math.min(1, d / len);
    const x = x1 + (x2 - x1) * t, y = y1 + (y2 - y1) * t;

    const trail = pts.slice(0, seg + 1).map(p => p.join(",")).concat(x + "," + y).join(" ");
    gTrail.innerHTML = "";
    el("polyline", {points: trail, fill: "none", stroke: "#FF4F9A", "stroke-width": 9,
      "stroke-linecap": "round", "stroke-linejoin": "round"}, gTrail);
    setCar(x, y, Math.atan2(y2 - y1, x2 - x1));

    if (t >= 1){
      seg++; d = 0;
      const node = route[seg];
      if (stops.includes(node) && !delivered.has(node)){
        delivered.add(node); drawPins();
        $("status").textContent = "📦 Delivered to " + NAMES[node] + " (" + node + ")";
        pause = 800;
      }
    }
    raf = requestAnimationFrame(frame);
  }
  raf = requestAnimationFrame(frame);
}

function resetAll(){
  if (raf) cancelAnimationFrame(raf);
  animating = false; document.body.classList.remove("busy");
  stops = []; delivered.clear();
  refresh();
}

$("startBtn").onclick = startDelivery;
$("resetBtn").onclick = resetAll;
refresh();
</script>
</body>
</html>
'''


class Handler(BaseHTTPRequestHandler):

    def _send(self, code, content_type, body):
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            data = json.dumps({"graph": graph, "locations": locations, "names": names})
            html = PAGE.replace("__DATA__", data)
            self._send(200, "text/html; charset=utf-8", html.encode("utf-8"))
        else:
            self._send(404, "text/plain", b"Not found")

    def do_POST(self):
        if self.path != "/api/route":
            self._send(404, "text/plain", b"Not found")
            return
        try:
            length = int(self.headers.get("Content-Length", 0))
            req = json.loads(self.rfile.read(length) or b"{}")
            result = plan(req.get("start", "A"), req.get("stops", []), req.get("algo", "UCS"),
                          int(req.get("traffic", 1)), int(req.get("weather", 0)))
            self._send(200, "application/json", json.dumps(result).encode())
        except Exception as e:
            self._send(400, "application/json", json.dumps({"error": str(e)}).encode())

    def log_message(self, *args):
        pass  # keep the terminal clean


# ==========================================
# 9. MAIN PROGRAM
# ==========================================

def main():
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    url = f"http://127.0.0.1:{server.server_port}"

    print("\n===================================")
    print(" SMART DELIVERY ROUTE OPTIMIZER")
    print("===================================")
    print(f"\nOpen this in your browser: {url}")
    print("(Press Ctrl+C here to stop)\n")

    threading.Timer(0.8, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped. Bye!")
        server.server_close()


if __name__ == "__main__":
    main()
