#!/usr/bin/env python3
"""Local web UI for ptpg.py.

    python packer_ui.py            # then open http://localhost:8765
    python packer_ui.py --port 9000

Needs the solver file ptpg.py next to it (shapely is used for the independent check and to draw the unused space).
Enter the plot, the rooms, the adjacencies and the interior rooms, press Run.
"""
import argparse
import json
import multiprocessing as mp
import os
import signal
import threading
import time
import uuid
import webbrowser
from urllib.parse import parse_qs, urlparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import ptpg as rp
from shapely.geometry import Polygon, box
from shapely.ops import unary_union


# --------------------------------------------------------------------------
# validation + solving
# --------------------------------------------------------------------------

def validate(poly, rects, adj, interior):
    """Return (errors, warnings, info). Mirrors the checks the solver makes
    so the UI can say what is wrong BEFORE the search starts."""
    errs, warns, info = [], [], {}
    if len(poly) < 4:
        errs.append("The plot needs at least 4 corners.")
        return errs, warns, info
    P = Polygon(poly)
    for i in range(len(poly)):
        (x1, y1), (x2, y2) = poly[i], poly[(i + 1) % len(poly)]
        if abs(x1 - x2) > 1e-9 and abs(y1 - y2) > 1e-9:
            errs.append(f"Edge {i + 1} ({x1:g},{y1:g})→({x2:g},{y2:g}) is slanted. "
                        "Plot edges must be horizontal or vertical.")
            break
    if not P.is_valid:
        errs.append("The plot outline crosses itself. List the corners in order "
                    "around the outline (like walking round it), not in zig-zag order.")
    elif P.area <= 1e-9:
        errs.append("The plot has zero area.")
    else:
        info["plot_area"] = P.area
    if not rects:
        errs.append("Add at least one room.")
    for i, (w, h) in rects.items():
        if w <= 0 or h <= 0:
            errs.append(f"Room {i} needs positive width and height.")
    for (a, b) in adj:
        if a == b:
            errs.append(f"Room {a} cannot be adjacent to itself.")
    if rects:
        total = sum(w * h for w, h in rects.values())
        info["rooms_area"] = total
        if "plot_area" in info:
            if total > info["plot_area"] + 1e-9:
                errs.append(f"Rooms need {total:g} area but the plot only has "
                            f"{info['plot_area']:g}.")
            elif total < info["plot_area"] - 1e-9:
                info["hole_area"] = info["plot_area"] - total
        if len(rects) > 1:
            deg = {i: 0 for i in rects}
            for (x, y) in adj:
                if x in deg and y in deg:
                    deg[x] += 1
                    deg[y] += 1
            lone = [i for i, d in deg.items() if d == 0]
            if lone:
                warns.append(f"Room(s) {', '.join(map(str, lone))} have no required neighbour. They may float anywhere "
                             "that touches no other room, which can make the search slow.")
        for i in interior:
            if i not in rects:
                errs.append(f"Interior room {i} does not exist.")
    if not errs:
        if any(abs(v - round(v)) > 1e-9 for w, h in rects.values() for v in (w, h)) or \
           any(abs(c - round(c)) > 1e-9 for p in poly for c in p):
            warns.append("The solver places rooms on whole units. With non-integer sizes a layout that needs a "
                         "fractional offset can be missed, so 'no layout' is only exact for whole-unit positions.")
        try:
            rp._lattice(poly, rects)
        except ValueError as ex:
            errs.append(str(ex))
    return errs, warns, info


def solve(data):
    poly = [tuple(map(float, p)) for p in data["polygon"]]
    rects = {int(k): (float(v[0]), float(v[1])) for k, v in data["rects"].items()}
    adj = {tuple(sorted((int(a), int(b)))) for a, b in data["adjacency"]}
    interior = {int(i) for i in data.get("interior", [])}
    tl = float(data.get("time_limit", 60))
    hole_free = data.get("hole_free", False) is True

    errs, warns, info = validate(poly, rects, adj, interior)
    if errs:
        return {"status": "invalid", "errors": errs}

    if "more_count" in data:
        count = max(1, min(int(data["more_count"]), getattr(rp, "MORE_MAX", 10)))
        initial = {int(i): tuple(v) for i, v in data["initial_layout"].items()}
        t0 = time.perf_counter()
        pool, complete, nodes = rp.find_layouts(
            poly, rects, sorted(adj), interior_ids=interior,
            max_layouts=getattr(rp, "MORE_POOL", 300), time_limit=tl, per_arrangement=1, hole_free=hole_free)
        # Seed the existing diversity selector with the initial solution so it
        # returns only alternatives sufficiently different from that solution.
        chosen = rp.pick_diverse([initial] + pool, k=count + 1)[1:]
        return {"status": "multiple", "seconds": round(time.perf_counter()-t0, 2),
                "nodes": nodes, "collected": len(pool), "complete": complete,
                "requested": count, "layouts": [layout_details(poly, rects, adj, interior, sol) for sol in chosen]}

    t0 = time.time()
    found, sol, nodes = rp.pack_cluster(poly, rects, sorted(adj), interior_ids=interior, time_limit=tl, hole_free=hole_free)
    dt = time.time() - t0
    out = {"status": {True: "solved", False: "none", None: "timeout"}[found],
           "nodes": nodes, "seconds": round(dt, 2), "info": info}
    if found:
        out.update(layout_details(poly, rects, adj, interior, sol))
    return out


def layout_details(poly, rects, adj, interior, sol):
    out = {}
    out["placements"] = {str(i): list(map(float, p)) for i, p in sol.items()}
    v = rp._verify(poly, sol, rects, sorted(adj), interior) or (0, 0, 0, 0)
    out["verify"] = {"overlaps": v[0], "outside": v[1], "wrong_adj": v[2], "int_touch": v[3]}
    left = Polygon(poly).difference(unary_union(
        [box(x, y, x + w, y + h) for x, y, w, h in sol.values()]))
    geoms = list(left.geoms) if left.geom_type in ("MultiPolygon", "GeometryCollection") else [left]
    out["hole"] = [list(g.exterior.coords) for g in geoms if g.geom_type == "Polygon" and g.area > 1e-9]
    return out


# --------------------------------------------------------------------------
# background jobs: every Run is its own process, so the page stays usable,
# several runs can go at once, and any run can be stopped
# --------------------------------------------------------------------------

JOBS = {}
JOBS_LOCK = threading.Lock()
MAX_RUNNING = max(2, os.cpu_count() or 2)


def _worker(data, conn):
    def _die(*_):
        for c in mp.active_children():
            c.terminate()
        os._exit(0)
    try:
        signal.signal(signal.SIGTERM, _die)
    except (ValueError, AttributeError, OSError):
        pass
    try:
        conn.send(solve(data))
    except Exception as ex:
        conn.send({"status": "invalid", "errors": [f"{type(ex).__name__}: {ex}"]})
    finally:
        conn.close()


def start_job(data):
    with JOBS_LOCK:
        running = sum(1 for j in JOBS.values() if j["result"] is None and not j["stopped"]
                      and j["proc"].is_alive())
        if running >= MAX_RUNNING:
            return {"errors": [f"{running} runs are already going. Stop one or wait for it to finish."]}
        parent, child = mp.Pipe(False)
        proc = mp.Process(target=_worker, args=(data, child))  # not daemon: the solver starts its own helper processes
        proc.start()
        child.close()
        jid = uuid.uuid4().hex[:10]
        JOBS[jid] = {"proc": proc, "conn": parent, "t0": time.time(), "result": None, "stopped": False}
        return {"job": jid}


def job_status(jid):
    with JOBS_LOCK:
        j = JOBS.get(jid)
        if not j:
            return {"state": "gone"}
        if j["result"] is None and not j["stopped"]:
            try:
                if j["conn"].poll():
                    j["result"] = j["conn"].recv()
                elif not j["proc"].is_alive():
                    j["result"] = {"status": "invalid", "errors": ["The search process ended unexpectedly."]}
            except (EOFError, OSError):
                j["result"] = {"status": "invalid", "errors": ["The search process ended unexpectedly."]}
        if j["result"] is not None:
            return {"state": "done", "result": j["result"]}
        secs = round(time.time() - j["t0"], 1)
        return {"state": "stopped" if j["stopped"] else "running", "seconds": secs}


def stop_job(jid):
    with JOBS_LOCK:
        j = JOBS.get(jid)
        if j and j["result"] is None and not j["stopped"]:
            j["stopped"] = True
            j["proc"].terminate()
    return {"ok": True}


# --------------------------------------------------------------------------
# HTTP
# --------------------------------------------------------------------------

class Handler(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype="application/json"):
        b = body if isinstance(body, bytes) else body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype + "; charset=utf-8")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def log_message(self, *a):
        pass

    def do_GET(self):
        if self.path.startswith("/status"):
            q = parse_qs(urlparse(self.path).query)
            self._send(200, json.dumps(job_status((q.get("job") or [""])[0])))
        elif self.path == "/":
            self._send(200, PAGE, "text/html")
        elif self.path == "/examples":
            ex = {}
            for k, e in rp.EXAMPLES.items():
                ex[str(k)] = {
                    "polygon": [list(p) for p in e["polygon"]],
                    "rects": {str(i): list(v) for i, v in e["rects"].items()},
                    "adjacency": [list(a) for a in (e.get("required_adjacency") or [])],
                    "interior": list(e.get("interior", ())),
                    "labels": {str(i): n for i, n in (e.get("labels") or {}).items()},
                }
            self._send(200, json.dumps(ex))
        else:
            self._send(404, "not found", "text/plain")

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        try:
            data = json.loads(self.rfile.read(n))
            if self.path == "/validate":
                poly = [tuple(map(float, p)) for p in data["polygon"]]
                rects = {int(k): (float(v[0]), float(v[1])) for k, v in data["rects"].items()}
                adj = {tuple(sorted((int(a), int(b)))) for a, b in data["adjacency"]}
                e, w, i = validate(poly, rects, adj, {int(x) for x in data.get("interior", [])})
                self._send(200, json.dumps({"errors": e, "warnings": w, "info": i}))
            elif self.path == "/start":
                poly = [tuple(map(float, p)) for p in data["polygon"]]
                rects = {int(k): (float(v[0]), float(v[1])) for k, v in data["rects"].items()}
                adj = {tuple(sorted((int(a), int(b)))) for a, b in data["adjacency"]}
                e, w, i = validate(poly, rects, adj, {int(x) for x in data.get("interior", [])})
                self._send(200, json.dumps({"errors": e} if e else start_job(data)))
            elif self.path == "/stop":
                self._send(200, json.dumps(stop_job(data.get("job", ""))))
            elif self.path == "/solve":
                self._send(200, json.dumps(solve(data)))
            else:
                self._send(404, "{}")
        except Exception as ex:  # surface any problem in the page
            self._send(200, json.dumps({"status": "invalid", "errors": [f"{type(ex).__name__}: {ex}"]}))


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Room packer</title>
<style>
:root{--bg:#f6f5f1;--card:#fff;--ink:#1d2327;--mut:#6b7279;--line:#dedbd2;--acc:#1f6f6b;--acc2:#e9f3f2;--bad:#b3261e;--badbg:#fbeceb;--ok:#1b6e3a;--okbg:#e7f4ec;--warn:#8a5a00;--warnbg:#fdf3dc;--int:#f4c06a;--room:#cfe3f4}
#@media (prefers-color-scheme:dark){:root{--bg:#171a1c;--card:#1f2326;--ink:#e8e6e1;--mut:#9aa1a6;--line:#343a3e;--acc:#5fb8b2;--acc2:#1d3231;--bad:#f2a29c;--badbg:#3a2220;--ok:#8fd3a8;--okbg:#1c3025;--warn:#e8c06a;--warnbg:#352c14;--int:#8a6a22;--room:#2c4a63}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.45 system-ui,-apple-system,Segoe UI,sans-serif}
header{padding:18px 24px 6px}h1{margin:0;font-size:20px}header p{margin:2px 0 0;color:var(--mut)}
main{display:grid;grid-template-columns:minmax(0,1.5fr) minmax(0,1fr);gap:18px;padding:14px 24px 40px;align-items:start}
@media(max-width:980px){main{grid-template-columns:1fr}}
section{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:14px 16px;margin-bottom:14px}
h2{margin:0 0 8px;font-size:13px;letter-spacing:.06em;text-transform:uppercase;color:var(--mut);display:flex;justify-content:space-between;align-items:center}
label{display:inline-flex;align-items:center;gap:6px}
input[type=number],input[type=text],select,textarea{background:var(--bg);color:var(--ink);border:1px solid var(--line);border-radius:7px;padding:5px 7px;font:inherit;width:70px}
textarea{width:100%;font-family:ui-monospace,monospace;font-size:13px}
input[type=text]{width:100%}
button{font:inherit;border:1px solid var(--line);background:var(--card);color:var(--ink);padding:6px 12px;border-radius:8px;cursor:pointer}
button:hover{border-color:var(--acc)}
button.primary{background:var(--acc);color:#fff;border-color:var(--acc);font-weight:600;padding:9px 20px}
button.primary:disabled{opacity:.5;cursor:wait}
button.ghost{border:none;color:var(--acc);padding:2px 6px}
.row{display:flex;gap:10px;flex-wrap:wrap;align-items:center;margin:6px 0}
.tabs{display:flex;gap:4px;margin-bottom:8px}.tabs button{border-radius:8px 8px 0 0;border-bottom:none}.tabs button.on{background:var(--acc2);border-color:var(--acc);color:var(--acc);font-weight:600}
table{border-collapse:collapse;width:100%}th{font-size:12px;color:var(--mut);font-weight:600;text-align:left;padding:2px 4px}td{padding:2px 4px}
td input[type=number]{width:62px}
.x{color:var(--mut);cursor:pointer;border:none;background:none;padding:0 6px}
.matrix{overflow:auto;max-height:300px}.matrix table{width:auto}.matrix td,.matrix th{padding:1px 2px;text-align:center;font-size:12px}
.matrix td.dead{background:var(--bg)}.matrix input{margin:0;width:15px;height:15px}
.msg{padding:8px 10px;border-radius:8px;margin:6px 0;font-size:14px}
.bad{background:var(--badbg);color:var(--bad)}.ok{background:var(--okbg);color:var(--ok)}.warn{background:var(--warnbg);color:var(--warn)}
.mut{color:var(--mut);font-size:13px}.stats{display:flex;gap:16px;flex-wrap:wrap;margin:6px 0 10px}.stats b{font-size:18px;display:block}
svg{width:100%;height:auto;background:var(--bg);border-radius:8px;border:1px solid var(--line)}
details summary{cursor:pointer;color:var(--mut);font-size:13px}.opts label{display:flex;margin:4px 0;font-size:13px}
.sticky{position:sticky;top:12px;max-height:calc(100vh - 24px);overflow:auto}
.run{border-top:1px solid var(--line);padding-top:8px;margin-top:8px}.run:first-child{border-top:none;margin-top:0;padding-top:0}.run h3{margin:0 0 4px;font-size:14px;display:flex;justify-content:space-between;align-items:center;gap:8px}
</style></head><body>
<header><h1>Room packer</h1><p>Enter a plot, rooms, and which rooms must touch. Press Run.</p></header>
<main>
<div>
 <section><h2>1 · Plot <span class="mut" id="plotArea"></span></h2>
  <div class="tabs"><button id="tabL" class="on">L-shape</button><button id="tabC">Custom corners</button></div>
  <div id="lbox">
   <div class="row"><label>Width <input type="number" id="W" value="10" min="1" step="any"></label>
   <label>Height <input type="number" id="H" value="10" min="1" step="any"></label></div>
   <div class="row"><label>Notch width <input type="number" id="nw" value="0" min="0" step="any"></label>
   <label>Notch height <input type="number" id="nh" value="0" min="0" step="any"></label>
   <label>Notch at <select id="nc" style="width:auto"><option value="tr">top-right</option><option value="tl">top-left</option><option value="br">bottom-right</option><option value="bl">bottom-left</option></select></label></div>
   <div class="mut">Notch 0 gives a plain rectangle.</div>
  </div>
  <div id="cbox" style="display:none">
   <textarea id="corners" rows="4" placeholder="one corner per line:&#10;0,0&#10;10,0&#10;10,10&#10;0,10"></textarea>
   <div class="mut">Go around the outline in order (either direction). Edges must be horizontal or vertical.</div>
  </div>
  <svg id="plotsvg" viewBox="0 0 10 10" style="margin-top:8px;max-height:170px"></svg>
 </section>

 <section><h2>2 · Rooms <span><span class="mut" id="roomArea"></span> <button class="ghost" id="addRoom">+ add room</button></span></h2>
  <div style="overflow-x:auto"><table id="rooms"><thead></thead><tbody></tbody></table></div>
  <div class="row"><b>Add a room:</b> <label>width <input type="number" id="qw" value="3" min="0" step="any" style="width:60px"></label> <label>height <input type="number" id="qh" value="3" min="0" step="any" style="width:60px"></label> <label>copies <input type="number" id="qn" value="1" min="1" style="width:50px"></label> <button id="qadd">Add</button></div>
  <div class="mut">Tick a box if the room in that row and the room in that column must share a wall (ticks are mirrored). Unticked pairs must not share a wall; corner contact is allowed unless hole-free packing is enabled. Rooms may be rotated. "Interior" = touches the plot boundary nowhere, not even at a corner. Other rooms may or may not touch it. Leftover space can be any shape.</div>
 </section>

 <section><h2>Run</h2>
  <div class="row"><label>Time limit <input type="number" id="tl" value="60" min="1"> s</label>
   <select id="exSel" style="width:auto"><option value="">Load example…</option></select>
   <button id="save">Save</button><button id="load">Load</button><input type="file" id="file" accept=".json" style="display:none"></div>
   <div class="mut" id="exampleNote" aria-live="polite"></div>
  <div class="row"><label>Require hole-free packing <select id="hf"><option value="no">No</option><option value="yes">Yes</option></select></label></div>
  <div class="mut">Yes: triangular bounded faces, no non-adjacent corner contact, and no enclosed unused regions.</div>
  <div id="problems"></div>
  <div class="row"><button class="primary" id="run">Run</button><span class="mut" id="runStat"></span></div>
 </section>
</div>
<div class="sticky">
 <section><h2>Graph <span class="mut">rooms and who must touch</span></h2>
  <svg id="graphsvg" viewBox="-170 -170 340 340" style="max-height:340px"></svg>
  <div class="mut" id="graphNote"></div></section>
 <section><h2>Result</h2>
  <div id="runs"><div class="mut">Nothing run yet.</div></div></section>
</div>
</main>
<div id="lock" style="display:none;position:fixed;inset:0;background:rgba(0,0,0,.45);z-index:50;align-items:center;justify-content:center">
 <div style="background:var(--card);color:var(--ink);padding:28px 36px;border-radius:14px;text-align:center;min-width:300px">
  <div style="font-size:18px;font-weight:600">Searching…</div>
  <div style="font-size:34px;margin:8px 0" id="lockTime">0.0 s</div>
  <div class="mut" id="lockLimit" style="margin-bottom:14px"></div>
  <button id="lockStop" style="padding:9px 26px;font-weight:600">Stop</button>
 </div>
</div>
<script>
const $=id=>document.getElementById(id);
let rooms=[{w:5,h:5,i:false},{w:5,h:5,i:false},{w:5,h:5,i:false},{w:5,h:5,i:false}];
let adj=new Set(["0-1","0-3","1-2","2-3"]);
let mode="L", timer=null;
let exampleBase=null;
const key=(a,b)=>a<b?a+"-"+b:b+"-"+a;

function polygon(){
 if(mode==="L"){
  const W=+$("W").value,H=+$("H").value,nw=+$("nw").value,nh=+$("nh").value,c=$("nc").value;
  if(!(nw>0&&nh>0)) return [[0,0],[W,0],[W,H],[0,H]];
  const P={tr:[[0,0],[W,0],[W,H-nh],[W-nw,H-nh],[W-nw,H],[0,H]],
           tl:[[0,0],[W,0],[W,H],[nw,H],[nw,H-nh],[0,H-nh]],
           br:[[0,0],[W-nw,0],[W-nw,nh],[W,nh],[W,H],[0,H]],
           bl:[[nw,0],[W,0],[W,H],[0,H],[0,nh],[nw,nh]]};
  return P[c];
 }
 return $("corners").value.split(/\n|;/).map(s=>s.trim()).filter(Boolean).map(s=>s.split(/[ ,]+/).map(Number));
}
function area(p){let a=0;for(let i=0;i<p.length;i++){const[x1,y1]=p[i],[x2,y2]=p[(i+1)%p.length];a+=x1*y2-x2*y1}return Math.abs(a)/2}
function esc(s){return String(s).replace(/[&<>]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;"}[c]))}

function drawPlot(){
 const p=polygon();const svg=$("plotsvg");
 if(p.length<3||p.some(q=>q.length<2||q.some(isNaN))){svg.innerHTML="";return}
 const xs=p.map(q=>q[0]),ys=p.map(q=>q[1]);const mx=Math.min(...xs),Mx=Math.max(...xs),my=Math.min(...ys),My=Math.max(...ys);
 const pad=Math.max(Mx-mx,My-my)*.06+.1;
 svg.setAttribute("viewBox",`${mx-pad} ${-(My+pad)} ${Mx-mx+2*pad} ${My-my+2*pad}`);
 svg.innerHTML=`<polygon points="${p.map(q=>q[0]+","+(-q[1])).join(" ")}" fill="var(--acc2)" stroke="var(--acc)" stroke-width="${pad/6}"/>`+
  p.map((q,i)=>`<text x="${q[0]}" y="${-q[1]}" font-size="${pad*.8}" fill="var(--mut)" text-anchor="middle" dy="-.3em">${i+1}</text>`).join("");
 $("plotArea").textContent="area "+(+area(p).toFixed(4));
}
function renderRooms(){
 const n=rooms.length;
 $("rooms").querySelector("thead").innerHTML="<tr><th></th><th>#</th><th title='optional label shown on the drawing'>Name</th><th>Width</th><th>Height</th><th title='must not touch the plot boundary, not even at a point'>Interior</th><th style='border-left:2px solid var(--line)'></th>"+rooms.map((r,j)=>`<th class="cj" data-j="${j}" style="text-align:center">${j}<br><small class="mut nmh">${(r.n||"").slice(0,8)}</small><br><small class="mut szh">${r.w}×${r.h}</small></th>`).join("")+"</tr>";
 const tb=$("rooms").querySelector("tbody");tb.innerHTML="";
 rooms.forEach((r,i)=>{const tr=document.createElement("tr");
  let ticks="";for(let j=0;j<n;j++)ticks+=j===i?`<td style="background:var(--bg)"></td>`:`<td style="text-align:center"><input type="checkbox" data-a="${i}" data-b="${j}" ${adj.has(key(i,j))?"checked":""}></td>`;
  tr.innerHTML=`<td><button class="x" title="remove room ${i}">✕</button></td><td><b>${i}</b></td><td><input type="text" class="nm" style="width:110px" placeholder="optional"></td><td><input type="number" min="0" step="any" value="${r.w}"></td><td><input type="number" min="0" step="any" value="${r.h}"></td><td><input type="checkbox" class="int" ${r.i?"checked":""}></td><td style="border-left:2px solid var(--line)"></td>${ticks}`;
  const [w,h]=tr.querySelectorAll("input[type=number]"),c=tr.querySelector("input.int"),nm=tr.querySelector("input.nm");nm.value=r.n||"";nm.oninput=()=>{r.n=nm.value;heads();updateExampleNote()};
  w.oninput=()=>{r.w=+w.value;changed();heads()};h.oninput=()=>{r.h=+h.value;changed();heads()};c.onchange=()=>{r.i=c.checked;changed()};
  tr.querySelector(".x").onclick=()=>{removeRoom(i)};
  tr.querySelectorAll("input[data-a]").forEach(t=>t.onchange=()=>{const k=key(+t.dataset.a,+t.dataset.b);t.checked?adj.add(k):adj.delete(k);syncTicks();changed()});
  tb.appendChild(tr)});
 const t=rooms.reduce((s,r)=>s+r.w*r.h,0);$("roomArea").textContent=n+" rooms · area "+(+t.toFixed(4));
 refreshTouches();
}
function heads(){document.querySelectorAll("th.cj").forEach(h=>{const r=rooms[+h.dataset.j];h.querySelector(".szh").textContent=r.w+"×"+r.h;h.querySelector(".nmh").textContent=(r.n||"").slice(0,8);h.title=r.n||""})}
function syncTicks(){document.querySelectorAll("input[data-a]").forEach(t=>{t.checked=adj.has(key(+t.dataset.a,+t.dataset.b))});refreshTouches()}
function removeRoom(k){
 rooms.splice(k,1);gpos={};const n=new Set();
 adj.forEach(e=>{let[a,b]=e.split("-").map(Number);if(a===k||b===k)return;if(a>k)a--;if(b>k)b--;n.add(key(a,b))});adj=n;renderRooms();changed()}
function refreshTouches(){}
let gpos={};
function layoutGraph(){
 const n=rooms.length,E=[...adj].map(e=>e.split("-").map(Number)).filter(([a,b])=>a<n&&b<n);
 for(const k of Object.keys(gpos))if(+k>=n)delete gpos[k];
 for(let i=0;i<n;i++)if(!gpos[i]){const a=2*Math.PI*i/Math.max(n,1);gpos[i]=[110*Math.cos(a)+(Math.random()-.5),110*Math.sin(a)+(Math.random()-.5)]}
 if(n<2)return E;
 const k=Math.sqrt(280*280/n)*.6;let T=22;
 for(let it=0;it<90;it++){
  const d=Array.from({length:n},()=>[0,0]);
  for(let i=0;i<n;i++)for(let j=i+1;j<n;j++){let dx=gpos[i][0]-gpos[j][0],dy=gpos[i][1]-gpos[j][1],l=Math.hypot(dx,dy)||.01,f=k*k/l;dx/=l;dy/=l;d[i][0]+=dx*f;d[i][1]+=dy*f;d[j][0]-=dx*f;d[j][1]-=dy*f}
  for(const[a,b]of E){let dx=gpos[a][0]-gpos[b][0],dy=gpos[a][1]-gpos[b][1],l=Math.hypot(dx,dy)||.01,f=l*l/k;dx/=l;dy/=l;d[a][0]-=dx*f;d[a][1]-=dy*f;d[b][0]+=dx*f;d[b][1]+=dy*f}
  for(let i=0;i<n;i++){const l=Math.hypot(d[i][0],d[i][1])||.01,m=Math.min(l,T);gpos[i][0]+=d[i][0]/l*m;gpos[i][1]+=d[i][1]/l*m;gpos[i][0]=Math.max(-150,Math.min(150,gpos[i][0]));gpos[i][1]=Math.max(-150,Math.min(150,gpos[i][1]))}
  T*=.95;
 }
 return E;
}
function drawGraph(){
 const n=rooms.length,E=layoutGraph(),deg=Array(n).fill(0);E.forEach(([a,b])=>{deg[a]++;deg[b]++});
 let g="";
 E.forEach(([a,b])=>g+=`<line x1="${gpos[a][0]}" y1="${gpos[a][1]}" x2="${gpos[b][0]}" y2="${gpos[b][1]}" stroke="var(--mut)" stroke-width="2"/>`);
 rooms.forEach((r,i)=>{const[x,y]=gpos[i],iso=n>1&&deg[i]===0;
  g+=`<circle cx="${x}" cy="${y}" r="15" fill="${r.i?"var(--int)":"var(--room)"}" stroke="${iso?"var(--bad)":"var(--ink)"}" stroke-width="${iso?3:1.5}"/><text x="${x}" y="${y}" font-size="15" font-weight="700" text-anchor="middle" dominant-baseline="central" fill="var(--ink)">${i}</text>`;
  if(r.n&&r.n.trim())g+=`<text x="${x}" y="${y+27}" font-size="13" text-anchor="middle" fill="var(--ink)">${esc(r.n.trim().slice(0,10))}</text>`});
 $("graphsvg").innerHTML=g;
 const iso=deg.map((d,i)=>d===0?i:-1).filter(i=>i>=0);
 $("graphNote").textContent=n+" rooms, "+E.length+" required pairs. Orange = interior room."+(n>1&&iso.length?" Not connected yet: room(s) "+iso.join(", ")+" have no neighbour.":"");
}
function payload(){
 const rs={},lb={};rooms.forEach((r,i)=>{rs[i]=[r.w,r.h];if(r.n&&r.n.trim())lb[i]=r.n.trim()});
 return {polygon:polygon(),rects:rs,labels:lb,adjacency:[...adj].map(e=>e.split("-").map(Number)),
  interior:rooms.map((r,i)=>r.i?i:-1).filter(i=>i>=0),time_limit:+$("tl").value,
  hole_free:$("hf").value==="yes",options:{}}
}
function exampleChanges(base, now){
 const notes=[], same=(a,b)=>JSON.stringify(a)===JSON.stringify(b);
 if(!same(base.polygon,now.polygon))notes.push("plot changed");
 const oldIds=Object.keys(base.rects),newIds=Object.keys(now.rects);
 if(oldIds.length!==newIds.length)notes.push(`room count ${oldIds.length} → ${newIds.length}`);
 const common=oldIds.filter(i=>Object.hasOwn(now.rects,i));
 const sizes=common.filter(i=>!same(base.rects[i],now.rects[i]));
 if(sizes.length)notes.push("dimensions changed: room(s) "+sizes.join(", "));
 const labels=common.filter(i=>(base.labels[i]||"")!==(now.labels[i]||""));
 if(labels.length)notes.push("labels changed: room(s) "+labels.join(", "));
 const pairs=p=>new Set(p.adjacency.map(([a,b])=>key(a,b)));
 const a=pairs(base),b=pairs(now);
 const added=[...b].filter(k=>!a.has(k)),removed=[...a].filter(k=>!b.has(k));
 if(added.length||removed.length)notes.push(`adjacency: +${added.length}, −${removed.length} pairs`);
 if(!same([...base.interior].sort(),[...now.interior].sort()))notes.push("interior rooms changed");
 if(base.hole_free!==now.hole_free)notes.push("hole-free packing: "+(now.hole_free?"Yes":"No"));
 if(base.time_limit!==now.time_limit)notes.push(`time limit ${base.time_limit} → ${now.time_limit} s`);
 return notes;
}
function updateExampleNote(){
 const id=$("exSel").value;
 if(!id||!exampleBase){$("exampleNote").textContent="";return}
 const notes=exampleChanges(exampleBase,payload());
 $("exampleNote").textContent=notes.length?`Example ${id} modified: ${notes.join("; ")}.`:"";
}
$("tl").addEventListener("input",updateExampleNote);
$("hf").addEventListener("change",()=>{clearResults();changed()});
function changed(){
 updateExampleNote();
 const t=rooms.reduce((s,r)=>s+r.w*r.h,0);$("roomArea").textContent=rooms.length+" rooms · area "+(+t.toFixed(4));
 drawPlot();drawGraph();clearTimeout(timer);timer=setTimeout(check,250)}
async function check(){
 let r;try{r=await (await fetch("/validate",{method:"POST",body:JSON.stringify(payload())})).json()}catch(e){return}
 let h="";(r.errors||[]).forEach(e=>h+=`<div class="msg bad">${esc(e)}</div>`);
 (r.warnings||[]).forEach(e=>h+=`<div class="msg warn">${esc(e)}</div>`);
 if(!(r.errors||[]).length){const i=r.info||{};
  h+=`<div class="msg ok">Input looks valid.${i.hole_area?` Rooms leave unused area ${+i.hole_area.toFixed(4)}.`:" The rooms fill the plot exactly."}</div>`}
 $("problems").innerHTML=h;$("run").dataset.bad=(r.errors||[]).length?1:"";
}
function fitLabel(x,y,w,h,txt,cap){
 const dims=+(+w).toFixed(2)+"\u00d7"+ +(+h).toFixed(2);
 txt=String(txt);const words=txt.split(/\s+/).filter(Boolean);let best=null;
 for(let n=1;n<=Math.max(1,txt.length);n++){
  const lines=[];let cur="";
  for(const wd of words){if(cur&&(cur+" "+wd).length>n){lines.push(cur);cur=wd}else cur=cur?cur+" "+wd:wd}
  if(cur)lines.push(cur);
  lines.push(dims);
  const L=Math.max(...lines.map(l=>l.length));
  const f=Math.min(cap,w*.84/(L*.62),h*.85/(lines.length*1.15));
  if(!best||f>best.f)best={f,lines}
 }
 const f=best.f,k=best.lines.length,cx=x+w/2,cy=-(y+h/2);
 return `<text font-size="${f}" text-anchor="middle" fill="var(--ink)" font-weight="600">`+best.lines.map((l,j)=>`<tspan x="${cx}" y="${cy+(j-(k-1)/2)*1.15*f}" dominant-baseline="central">${esc(l)}</tspan>`).join("")+`</text>`}
function drawResult(res,p,uid){
 const poly=p.polygon;
 const xs=poly.map(q=>q[0]),ys=poly.map(q=>q[1]);const mx=Math.min(...xs),Mx=Math.max(...xs),my=Math.min(...ys),My=Math.max(...ys);
 const pad=Math.max(Mx-mx,My-my)*.04;const s=Math.max(Mx-mx,My-my)/22;
 let g=`<svg viewBox="${mx-pad} ${-(My+pad)} ${Mx-mx+2*pad} ${My-my+2*pad}">`;
 g+=`<polygon points="${poly.map(q=>q[0]+","+(-q[1])).join(" ")}" fill="none" stroke="var(--ink)" stroke-width="${s/4}"/>`;
 (res.hole||[]).forEach(h=>g+=`<polygon points="${h.map(q=>q[0]+","+(-q[1])).join(" ")}" fill="url(#hatch${uid})" stroke="var(--mut)" stroke-dasharray="${s/2}" stroke-width="${s/8}"/>`);
 const pl=p,inter=new Set(pl.interior);
 for(const[i,[x,y,w,h]]of Object.entries(res.placements)){
  g+=`<rect x="${x}" y="${-(y+h)}" width="${w}" height="${h}" fill="${inter.has(+i)?"var(--int)":"var(--room)"}" stroke="var(--ink)" stroke-width="${s/8}"/>`+
     fitLabel(x,y,w,h,pl.labels[i]||i,s*1.3)}
 return g.replace("<svg ",`<svg `)+`<defs><pattern id="hatch${uid}" width="${s}" height="${s}" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><line x1="0" y1="0" x2="0" y2="${s}" stroke="var(--mut)" stroke-width="${s/10}"/></pattern></defs></svg>`;
}
let runs=[],runSeq=0,poller=null,lockT=null;
function lockUI(r){
 document.querySelector("main").inert=true;$("lock").style.display="flex";
 $("lockLimit").textContent="Time limit "+r.p.time_limit+" s. Everything else is locked until it finishes or you stop it.";
 const t0=Date.now();clearInterval(lockT);lockT=setInterval(()=>{$("lockTime").textContent=((Date.now()-t0)/1000).toFixed(1)+" s"},100);
 $("lockStop").onclick=async()=>{$("lockStop").disabled=true;await fetch("/stop",{method:"POST",body:JSON.stringify({job:r.job})});r.state="stopped";unlockUI();renderOne(r)};
 $("lockStop").disabled=false;
}
function unlockUI(){clearInterval(lockT);$("lock").style.display="none";document.querySelector("main").inert=false}
function resultHtml(r){
 const res=r.res,p=r.p;
 if(res.status==="invalid")return res.errors.map(e=>`<div class="msg bad">${esc(e)}</div>`).join("");
 const stats=`<div class="stats"><div><b>${res.seconds}s</b>time</div><div><b>${res.nodes}</b>search nodes</div></div>`;
 if(res.status==="multiple"){
  const note=`<div class="msg ${res.layouts.length?"ok":"warn"}">Found ${res.layouts.length} of ${res.requested} requested additional layouts. Collected ${res.collected} candidates; ${res.complete?"search completed":"search stopped at a limit"}. The diversity rule may return fewer than requested.</div>`;
  return note+stats+res.layouts.map((lay,i)=>`<h3>Alternative ${i+1}</h3><div class="mut">Checked: ${lay.verify.overlaps} overlaps, ${lay.verify.outside} outside, ${lay.verify.wrong_adj} wrong adjacencies, ${lay.verify.int_touch} interior boundary contacts.</div>`+drawResult(lay,p,r.n+"_"+i)).join("");
 }
 if(res.status==="solved"){const v=res.verify;
  return `<div class="msg ok"><b>Layout found.</b> Checked: ${v.overlaps} overlaps, ${v.outside} outside the plot, ${v.wrong_adj} wrong touch/no-touch pairs, ${v.int_touch} interior rooms touching the wall.</div>`+stats+drawResult(res,p,r.n)+
   `<div class="mut" style="margin-top:6px">Blue = ordinary room, orange = interior room, hatched = unused space.</div>`+
   `<div class="row"><label>Additional layouts <input id="moreCount${r.n}" type="number" min="1" max="10" value="3"></label><button data-more="${r.n}">Find more layouts</button></div><div class="mut">Uses this result's original input and time limit; only sufficiently different layouts are shown.</div>`}
 if(res.status==="none")
  return `<div class="msg warn"><b>No valid layout exists.</b> The search ran to completion and covered every case (rooms placed on whole units).</div>`+stats;
 return `<div class="msg warn"><b>Timed out</b> after ${res.seconds}s. Undecided. Try a longer time limit.</div>`+stats;
}
function runHtml(r){
 const rooms_n=Object.keys(r.p.rects).length;let body,head;
 if(r.state==="running"){head="running";body=`<div class="mut">Searching…</div>`}
 else if(r.state==="stopped"){head="stopped";body=`<div class="msg warn">Stopped before it finished.</div>`}
 else{head="";body=resultHtml(r)}
 return `<h3><span>${r.p.more_count?"Additional layouts · ":""}${rooms_n} rooms</span><span>${head}</span></h3>${body}`;
}
function renderRuns(){
 const box=$("runs");
 if(!runs.length){box.innerHTML='<div class="mut">Nothing run yet.</div>';return}
 box.innerHTML=runs.map(r=>`<div class="run" id="run${r.n}">${runHtml(r)}</div>`).join("");
 const running=runs.filter(r=>r.state==="running").length;$("runStat").textContent=running?running+" running":"";
}
function clearResults(){
 runs=[];clearInterval(poller);poller=null;$("runStat").textContent="";renderRuns();
}
function renderOne(r){const d=$("run"+r.n);if(d)d.innerHTML=runHtml(r);const running=runs.filter(x=>x.state==="running").length;$("runStat").textContent=running?running+" running":""}
async function poll(){
 const live=runs.filter(r=>r.state==="running");
 if(!live.length){clearInterval(poller);poller=null;return}
 for(const r of live){
  let st;try{st=await (await fetch("/status?job="+r.job)).json()}catch(e){continue}
  if(!runs.includes(r)||r.state!=="running")continue;
  if(st.state==="done"){r.state="done";r.res=st.result;unlockUI();renderOne(r)}
  else if(st.state==="stopped"){r.state="stopped";unlockUI();renderOne(r)}
  else if(st.state==="gone"){r.state="done";r.res={status:"invalid",errors:["The server no longer knows this run (it was restarted)."]};unlockUI();renderOne(r)}
  else{r.secs=Math.floor(st.seconds);const e=$("el"+r.n);if(e)e.textContent=r.secs}
 }
}
$("run").onclick=async()=>{
 if($("run").dataset.bad){$("runStat").textContent="Fix the problems listed above first.";return}
 const p=payload();let r;
 try{r=await (await fetch("/start",{method:"POST",body:JSON.stringify(p)})).json()}catch(e){r={errors:[String(e)]}}
 if(r.errors){$("runStat").textContent=r.errors[0];return}
 const nr={n:++runSeq,job:r.job,p:p,state:"running",secs:0};runs=[nr];renderRuns();lockUI(nr);
 if(!poller)poller=setInterval(poll,700);
};
$("runs").onclick=async e=>{
 const more=e.target.dataset.more;
 if(more){
  const base=runs.find(x=>x.n===+more);
  if(!base||base.res?.status!=="solved"||runs.some(x=>x.state==="running"))return;
  const count=+$(`moreCount${more}`).value;
  if(!Number.isInteger(count)||count<1||count>10){$(`moreCount${more}`).reportValidity();return;}
  e.target.disabled=true;
  const p={...base.p,more_count:count,initial_layout:base.res.placements};let result;
  try{result=await (await fetch("/start",{method:"POST",body:JSON.stringify(p)})).json()}catch(err){result={errors:[String(err)]}}
  e.target.disabled=false;
  if(result.errors||!result.job){$("runStat").textContent=(result.errors||["Could not start search."])[0];return;}
  const nr={n:++runSeq,job:result.job,p,state:"running",secs:0};runs=[base,nr];renderRuns();lockUI(nr);
  if(!poller)poller=setInterval(poll,700);
  return;
 }
 const st=e.target.dataset.stop,del=e.target.dataset.del;
 if(st){await fetch("/stop",{method:"POST",body:JSON.stringify({job:st})});const r=runs.find(x=>x.job===st);if(r){r.state="stopped";renderOne(r)}}
 
};
// plot controls
["W","H","nw","nh","nc","corners"].forEach(id=>$(id).addEventListener("input",changed));
$("tabL").onclick=()=>{mode="L";$("tabL").className="on";$("tabC").className="";$("lbox").style.display="";$("cbox").style.display="none";changed()};
$("tabC").onclick=()=>{mode="C";if(!$("corners").value)$("corners").value=polygon().map(q=>q.join(",")).join("\n");$("tabC").className="on";$("tabL").className="";$("cbox").style.display="";$("lbox").style.display="none";changed()};
$("addRoom").onclick=()=>{rooms.push({w:3,h:3,i:false});renderRooms();changed()};
$("qadd").onclick=()=>{for(let k=0;k<+$("qn").value;k++)rooms.push({w:+$("qw").value,h:+$("qh").value,i:false});renderRooms();changed()};
function setState(d){
 $("tl").value=d.time_limit??60;
 $("hf").value=d.hole_free===true?"yes":"no";
 mode="C";$("tabC").onclick();$("corners").value=d.polygon.map(q=>q.join(",")).join("\n");
 const n=Math.max(...Object.keys(d.rects).map(Number))+1;
 rooms=[];for(let i=0;i<n;i++){const r=d.rects[i]||[1,1];rooms.push({w:r[0],h:r[1],i:(d.interior||[]).includes(i),n:(d.labels||{})[i]||""})}
 adj=new Set(d.adjacency.map(([a,b])=>key(a,b)));gpos={};clearResults();renderRooms();changed()}
$("save").onclick = () => {
    const p = payload();
    const content = "{\n" +
        Object.entries(p).map(([k, v]) =>
            "  " + JSON.stringify(k) + ": " + JSON.stringify(v)
        ).join(",\n") +
        "\n}\n";

    const a = document.createElement("a");
    a.href = URL.createObjectURL(
        new Blob([content], {type: "application/json"})
    );
    a.download = "packer_example.json";
    a.click();
};
$("load").onclick=()=>$("file").click();
$("file").onchange=async e=>{
 const f=e.target.files[0];if(!f)return;
 try{const d=JSON.parse(await f.text());$("exSel").value="";exampleBase=null;setState(d)}
 catch(err){$("runStat").textContent="Could not load file: "+err.message}
 finally{e.target.value=""}
};
fetch("/examples").then(r=>r.json()).then(ex=>{for(const k in ex){const o=document.createElement("option");o.value=k;o.textContent=`Example ${k} (${Object.keys(ex[k].rects).length} rooms)`;$("exSel").appendChild(o)}
 $("exSel").onchange=()=>{
  const id=$("exSel").value;exampleBase=null;
  if(id){setState(ex[id]);exampleBase=payload()}
  updateExampleNote();
 }});
renderRooms();changed();
</script></body></html>
"""

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    url = f"http://localhost:{a.port}"
    print(f"Room packer UI running at {url}   (Ctrl+C to stop)")
    if not a.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass