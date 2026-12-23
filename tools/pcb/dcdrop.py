#!/usr/bin/env python3
"""KiCad python: DC voltage-drop model of one net's copper (tracks + vias + pads; ideal ground return).
Every track segment is a resistor rho*L/(w*t); a via is the plated barrel; pads join whatever touches them.
Loads are constant currents at pads; the source is a pad held at V_in - I_total * R_switch.
usage: dcdrop.py board.kicad_pcb [--px mA] [--amp mA] [--buck mA] [--ldo mA] [--vin V] [--rsw ohm] [--top N]
Prints the voltage at every load and the segments that drop the most on the way to U13.5."""
import sys, math, argparse, collections
import pcbnew
ap = argparse.ArgumentParser()
ap.add_argument("board"); ap.add_argument("--net", default="+5V")
ap.add_argument("--px", type=float, default=36); ap.add_argument("--amp", type=float, default=450)
ap.add_argument("--buck", type=float, default=250); ap.add_argument("--ldo", type=float, default=40)
ap.add_argument("--buf", type=float, default=1)
ap.add_argument("--vin", type=float, default=4.75); ap.add_argument("--rsw", type=float, default=0.080)
ap.add_argument("--debug", action="store_true"); ap.add_argument("--top", type=int, default=12); ap.add_argument("--quiet", action="store_true")
a = ap.parse_args()
RHO, T = 1.72e-8, 35e-6                    # copper, 1 oz outer layers
VIA_R = lambda drill: RHO * 1.6e-3 / (math.pi * drill * 20e-6)     # 20 um plating, 1.6 mm board
mm = pcbnew.ToMM
b = pcbnew.LoadBoard(a.board)
code = b.FindNet(a.net).GetNetCode()
tracks = [t for t in b.GetTracks() if t.GetNetCode() == code]
pads = [p for fp in b.GetFootprints() for p in fp.Pads() if p.GetNetCode() == code]
segs = [t for t in tracks if t.GetClass() == "PCB_TRACK"]
vias = [t for t in tracks if t.GetClass() == "PCB_VIA"]
assert not any(z.GetNetCode() == code for z in b.Zones()), "net has zones: not modelled"

nodes = {}                                  # key -> index
def node(key):
    if key not in nodes:
        nodes[key] = len(nodes)
    return nodes[key]
edges = []                                  # (i, j, R, label)
R_JOIN = 1e-5

def pt(v):
    return (round(mm(v.x), 4), round(mm(v.y), 4))

LAYERS = {pcbnew.F_Cu: "F", pcbnew.B_Cu: "B"}
padnode = {}
for p in pads:
    k = ("pad", p.GetParentFootprint().GetReference(), p.GetNumber(), id(p))
    padnode[(p.GetParentFootprint().GetReference(), p.GetNumber())] = node(k)
    p._k = k
# split points: every track endpoint / via that lands on the interior of another segment
cuts = collections.defaultdict(set)
ends = [(pt(t.GetStart()), t.GetLayer()) for t in segs] + [(pt(t.GetEnd()), t.GetLayer()) for t in segs] + \
       [(pt(v.GetPosition()), L) for v in vias for L in LAYERS]
for s in segs:
    for (x, y), L in ends:
        if L != s.GetLayer():
            continue
        P = pcbnew.VECTOR2I(pcbnew.FromMM(x), pcbnew.FromMM(y))
        if (x, y) in (pt(s.GetStart()), pt(s.GetEnd())):
            continue
        if s.HitTest(P, 0):
            cuts[id(s)].add((x, y))
trace_edges = {}
for s in segs:
    L = LAYERS[s.GetLayer()]
    A, Bp = pt(s.GetStart()), pt(s.GetEnd())
    dx, dy = Bp[0] - A[0], Bp[1] - A[1]; ln2 = dx * dx + dy * dy or 1e-12
    pts = sorted({A, Bp} | cuts[id(s)], key=lambda q: ((q[0] - A[0]) * dx + (q[1] - A[1]) * dy) / ln2)
    w = mm(s.GetWidth()) * 1e-3
    for q1, q2 in zip(pts, pts[1:]):
        Lm = math.hypot(q2[0] - q1[0], q2[1] - q1[1]) * 1e-3
        i, j = sorted((node((L,) + q1), node((L,) + q2)))
        resistance = max(RHO * Lm / (w * T), R_JOIN)
        if (i, j) not in trace_edges or resistance < trace_edges[i, j][2]:
            trace_edges[i, j] = (i, j, resistance, f"{L}.Cu {q1}-{q2} w{mm(s.GetWidth()):.2f}")
edges.extend(trace_edges.values())
for v in vias:
    q = pt(v.GetPosition())
    edges.append((node(("F",) + q), node(("B",) + q), VIA_R(mm(v.GetDrillValue()) * 1e-3), f"via {q}"))
# end caps that overlap without either end lying on the other track (autorouter staircases)
wid = collections.defaultdict(float)
for s in segs:
    L = LAYERS[s.GetLayer()]
    for q in (pt(s.GetStart()), pt(s.GetEnd())):
        wid[(L,) + q] = max(wid[(L,) + q], mm(s.GetWidth()))
keys = list(wid)
for i1, k1 in enumerate(keys):
    for k2 in keys[i1 + 1:]:
        if k1[0] != k2[0]:
            continue
        d = math.hypot(k1[1] - k2[1], k1[2] - k2[2])
        if 0 < d < (wid[k1] + wid[k2]) / 2:
            if tuple(sorted((nodes[k1], nodes[k2]))) in trace_edges:
                continue
            w = min(wid[k1], wid[k2]) * 1e-3
            edges.append((node(k1), node(k2), max(RHO * d * 1e-3 / (w * T), R_JOIN), f"{k1[0]}.Cu cap {k1[1:]}~{k2[1:]}"))
# pads join every node of their layer that they contain
for key, i in list(nodes.items()):
    if key[0] not in ("F", "B"):
        continue
    P = pcbnew.VECTOR2I(pcbnew.FromMM(key[1]), pcbnew.FromMM(key[2]))
    lay = pcbnew.F_Cu if key[0] == "F" else pcbnew.B_Cu
    for p in pads:
        if p.IsOnLayer(lay) and p.HitTest(P, 0):
            edges.append((i, nodes[p._k], R_JOIN, "pad join"))
    for v in vias:                          # track ends that land on a via ring but not at its centre
        q = pt(v.GetPosition())
        if (key[1], key[2]) != q and v.HitTest(P, 0):
            edges.append((i, node((key[0],) + q), R_JOIN, "via join"))

n = len(nodes)
src = padnode[("U2", "1")]
loads = collections.defaultdict(float)      # node -> A
def load(ref, num, mA):
    loads[padnode[(ref, num)]] += mA / 1000
LED_VDD = []
for fp in b.GetFootprints():
    if fp.GetReference().startswith("LED") and fp.GetValue().startswith("SK6812"):
        for p in fp.Pads():
            if p.GetNetCode() == code:
                LED_VDD.append((fp.GetReference(), p.GetNumber()))
for r, num in LED_VDD:
    load(r, num, a.px)
load("U12", "6", a.amp); load("U3", "4", a.buck); load("U4", "1", a.ldo); load("U13", "5", a.buf)
I = sum(loads.values())
Vs = a.vin - I * a.rsw

# conductance system for the non-source nodes, solved by conjugate gradient
adj = collections.defaultdict(lambda: collections.defaultdict(float))
for i, j, R, _ in edges:
    if i == j:
        continue
    g = 1 / R
    adj[i][j] += g; adj[j][i] += g
diag = [sum(adj[i].values()) for i in range(n)]
# connectivity from the source
seen, todo = {src}, [src]
while todo:
    c = todo.pop()
    for j in adj[c]:
        if j not in seen:
            seen.add(j); todo.append(j)
if "--debug" in sys.argv:
    inv = {i: k for k, i in nodes.items()}
    for i in sorted(seen): print("SEEN", inv[i], file=sys.stderr)
cut_off = [k for k, i in nodes.items() if i not in seen and i in loads]
assert not cut_off, f"loads not connected to the source: {cut_off}"
idx = [i for i in range(n) if i != src and i in seen]
pos = {i: k for k, i in enumerate(idx)}
# unknown: drop d = Vs - V (so the source is 0); G d = I_load
def matvec(x):
    out = [0.0] * len(idx)
    for k, i in enumerate(idx):
        s = diag[i] * x[k]
        for j, g in adj[i].items():
            if j in pos:
                s -= g * x[pos[j]]
        out[k] = s
    return out
bvec = [loads.get(i, 0.0) for i in idx]
x = [0.0] * len(idx); r = bvec[:]; Mi = [1 / diag[i] for i in idx]
z = [r[k] * Mi[k] for k in range(len(idx))]; p = z[:]; rz = sum(r[k] * z[k] for k in range(len(idx)))
for it in range(20000):
    if max(map(abs, r), default=0) < 1e-12:
        break
    Ap = matvec(p); alpha = rz / sum(p[k] * Ap[k] for k in range(len(idx)))
    x = [x[k] + alpha * p[k] for k in range(len(idx))]; r = [r[k] - alpha * Ap[k] for k in range(len(idx))]
    z = [r[k] * Mi[k] for k in range(len(idx))]; rz2 = sum(r[k] * z[k] for k in range(len(idx)))
    p = [z[k] + rz2 / rz * p[k] for k in range(len(idx))]; rz = rz2
else:
    sys.exit("Voltage solver failed to converge")
V = {i: Vs - (x[pos[i]] if i in pos else 0.0) for i in seen}
out = {"I": I, "Vs": Vs, "U13": V[padnode[("U13", "5")]], "U12": V[padnode[("U12", "6")]], "U3": V[padnode[("U3", "4")]],
       "U4": V[padnode[("U4", "1")]], "LEDmin": min(V[padnode[k]] for k in LED_VDD)}
worst_led = min(LED_VDD, key=lambda k: V[padnode[k]])
if not a.quiet:
    print(f"{a.net}: {len(segs)} segments, {len(vias)} vias, {n} nodes; load {I*1000:.0f} mA; "
          f"U2 out {Vs:.3f} V (Vin {a.vin} V, Rsw {a.rsw*1000:.0f} mOhm)")
    for k in ("U13", "U12", "U3", "U4"):
        print(f"  {k:4s} {out[k]:.3f} V")
    print(f"  LEDs  min {out['LEDmin']:.3f} V at {worst_led[0]}; "
          + ", ".join(f"{r}={V[padnode[(r, nn)]]:.2f}" for r, nn in sorted(LED_VDD, key=lambda k: int(k[0][3:]))))
    # biggest drops along the way to U13 (by |dV| per edge, among edges carrying current)
    drops = []
    for i, j, R, lab in edges:
        if i in V and j in V and lab.startswith(("F", "B", "via")):
            dv = abs(V[i] - V[j])
            drops.append((dv, dv / R, lab))
    print("  largest single-segment drops:")
    for dv, cur, lab in sorted(drops, reverse=True)[:a.top]:
        print(f"    {dv*1000:6.1f} mV  {cur*1000:6.0f} mA  {lab}")
print("RESULT", " ".join(f"{k}={v:.4f}" for k, v in out.items()))
