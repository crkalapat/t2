#!/usr/bin/env python3
"""KiCad python: route the few connections Freerouting left open, with a small 2-layer A* grid router.
For every net with more than one copper island, connect the smaller islands to the largest one.
usage: fixroute.py NET [NET...]"""
import sys, os, math, heapq
import pcbnew

PCB = os.environ.get("FR_PCB") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "pcb", "T2.kicad_pcb")
mm, F = pcbnew.ToMM, pcbnew.FromMM
b = pcbnew.LoadBoard(PCB)
outline = pcbnew.SHAPE_POLY_SET()
if not b.GetBoardPolygonOutlines(outline, False):
    raise ValueError("Routing requires a closed board outline")
SMD = [p for fp in b.GetFootprints() for p in fp.Pads() if p.GetAttribute() == pcbnew.PAD_ATTRIB_SMD]
LAYERS = [pcbnew.F_Cu, pcbnew.B_Cu]
STEP = 0.05
W = float(os.environ.get("FR_W", 0.25))
CLR = float(os.environ.get("FR_CLR", 0.16))
VIA_D, VIA_DRILL = float(os.environ.get("FR_VIA", 0.6)), float(os.environ.get("FR_DRILL", 0.3))
_ka = os.environ.get("FR_KEEPAWAY")   # e.g. "MICL_,MICR_,ECHO_REF:0.8" -> extra clearance to those nets
KEEPAWAY = (_ka.split(":")[0].split(","), float(_ka.split(":")[1])) if _ka else None
CX, CY, HOLE_KEEP = 140.0, float(os.environ.get("FR_CY", 150.5)), 18.5 + 1.2

def items_of_net(code):
    pads = [p for fp in b.GetFootprints() for p in fp.Pads() if p.GetNetCode() == code]
    trks = [t for t in b.GetTracks() if t.GetNetCode() == code]
    return pads, trks

def islands(code):
    """union-find on same-net copper via geometric contact"""
    pads, trks = items_of_net(code)
    its = pads + trks
    parent = list(range(len(its)))
    def f(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]; i = parent[i]
        return i
    def ends(x):
        return [x.GetStart(), x.GetEnd()] if x.GetClass() == "PCB_TRACK" else [x.GetPosition()]
    def touch(a, c):
        if not any(a.IsOnLayer(L) and c.IsOnLayer(L) for L in LAYERS):
            return False
        return any(a.HitTest(p, F(0.01)) for p in ends(c)) or any(c.HitTest(p, F(0.01)) for p in ends(a))
    for i in range(len(its)):
        for j in range(i + 1, len(its)):
            if f(i) != f(j) and touch(its[i], its[j]):
                parent[f(i)] = f(j)
    groups = {}
    for i, it in enumerate(its):
        groups.setdefault(f(i), []).append(it)
    return sorted(groups.values(), key=len, reverse=True)

def obstacles_near(code, box):
    x0, y0, x1, y1 = box
    out = {L: [] for L in LAYERS}
    allpads = [p for fp in b.GetFootprints() for p in fp.Pads()]
    for it in allpads + list(b.GetTracks()):
        if it.GetNetCode() == code:
            continue
        bb = it.GetBoundingBox()
        if mm(bb.GetRight()) < x0 - 1 or mm(bb.GetLeft()) > x1 + 1 or mm(bb.GetBottom()) < y0 - 1 or mm(bb.GetTop()) > y1 + 1:
            continue
        for L in LAYERS:
            npth = it.GetClass() == "PAD" and it.GetAttribute() == pcbnew.PAD_ATTRIB_NPTH
            if it.IsOnLayer(L) or npth:          # non-plated holes block every layer
                out[L].append(it)
    return out

def route(code, src, dst):
    pts = []
    for it in src + dst:
        bb = it.GetBoundingBox(); pts += [(mm(bb.GetLeft()), mm(bb.GetTop())), (mm(bb.GetRight()), mm(bb.GetBottom()))]
    sx = [p[0] for p in pts]; sy = [p[1] for p in pts]
    # search window: around the source group, growing until a path exists
    for margin in [float(m) for m in os.environ.get("FR_MARGINS", "3,6,10,18").split(",")]:
        srcbb = [min(mm(i.GetBoundingBox().GetLeft()) for i in src), min(mm(i.GetBoundingBox().GetTop()) for i in src),
                 max(mm(i.GetBoundingBox().GetRight()) for i in src), max(mm(i.GetBoundingBox().GetBottom()) for i in src)]
        box = (srcbb[0] - margin, srcbb[1] - margin, srcbb[2] + margin, srcbb[3] + margin)
        res = astar(code, src, dst, box)
        if res:
            return res
    return None

def astar(code, src, dst, box):
    obs = obstacles_near(code, box)
    nx = int((box[2] - box[0]) / STEP) + 1; ny = int((box[3] - box[1]) / STEP) + 1
    def xy(i, j): return box[0] + i * STEP, box[1] + j * STEP
    blocked = {}
    def isblocked(L, i, j, r):
        k = (L, i, j, r)
        if k in blocked: return blocked[k]
        x, y = xy(i, j)
        v = False
        p = pcbnew.VECTOR2I(F(x), F(y))
        if (math.hypot(x - CX, y - CY) < HOLE_KEEP + r or not outline.Contains(p)
                or outline.CollideEdge(p, None, F(0.5 + r))):
            v = True
        else:
            for it in obs[L]:
                extra = 0.07 if (it.GetClass() == "PAD" and it.GetAttribute() == pcbnew.PAD_ATTRIB_NPTH) else 0.0   # 0.25 hole clearance
                if KEEPAWAY and any(k in it.GetNetname() for k in KEEPAWAY[0]):
                    extra = max(extra, KEEPAWAY[1])
                if it.HitTest(p, F(CLR + r + extra)):
                    v = True; break
        blocked[k] = v; return v
    def in_land(i, j):
        """never drop a via into any SMD land (review F5), whatever its net"""
        x, y = xy(i, j); p = pcbnew.VECTOR2I(F(x), F(y))
        return any(s.HitTest(p, F(VIA_D / 2 + 0.05)) for s in SMD if abs(mm(s.GetPosition().x) - x) < 4 and abs(mm(s.GetPosition().y) - y) < 4)
    def on(group, L, i, j):
        x, y = xy(i, j); p = pcbnew.VECTOR2I(F(x), F(y))
        return any(it.IsOnLayer(L) and it.HitTest(p, 0) for it in group)
    # targets: grid cells inside destination copper
    dcells = set()
    for it in dst:
        bb = it.GetBoundingBox()
        for i in range(max(0, int((mm(bb.GetLeft()) - box[0]) / STEP)), min(nx, int((mm(bb.GetRight()) - box[0]) / STEP) + 2)):
            for j in range(max(0, int((mm(bb.GetTop()) - box[1]) / STEP)), min(ny, int((mm(bb.GetBottom()) - box[1]) / STEP) + 2)):
                for li, L in enumerate(LAYERS):
                    if on([it], L, i, j):
                        dcells.add((li, i, j))
    if not dcells:
        return None
    start = []
    for it in src:
        bb = it.GetBoundingBox()
        for i in range(max(0, int((mm(bb.GetLeft()) - box[0]) / STEP)), min(nx, int((mm(bb.GetRight()) - box[0]) / STEP) + 2)):
            for j in range(max(0, int((mm(bb.GetTop()) - box[1]) / STEP)), min(ny, int((mm(bb.GetBottom()) - box[1]) / STEP) + 2)):
                for li, L in enumerate(LAYERS):
                    if on([it], L, i, j):
                        start.append((li, i, j))
    tgt = list(dcells)
    def h(n):
        return min(math.hypot(n[1] - t[1], n[2] - t[2]) for t in tgt[:: max(1, len(tgt) // 40)]) * STEP
    openq = []; g = {}; came = {}
    for s in start:
        g[s] = 0.0; heapq.heappush(openq, (h(s), s))
    nb = [(1, 0, 1), (-1, 0, 1), (0, 1, 1), (0, -1, 1), (1, 1, 1.414), (1, -1, 1.414), (-1, 1, 1.414), (-1, -1, 1.414)]
    expanded = 0
    while openq and expanded < int(os.environ.get("FR_MAXEXP", 400000)):
        _, n = heapq.heappop(openq); expanded += 1
        if n in dcells:
            path = [n]
            while path[-1] in came:
                path.append(came[path[-1]])
            return smooth(path[::-1], isblocked, dcells, g), box
        li, i, j = n
        for di, dj, c in nb:
            m = (li, i + di, j + dj)
            if not (0 <= m[1] < nx and 0 <= m[2] < ny): continue
            startcell = m in g and g[m] == 0.0
            if not startcell and m not in dcells and isblocked(LAYERS[li], m[1], m[2], W / 2): continue
            ng = g[n] + c * STEP
            if ng < g.get(m, 1e9):
                g[m] = ng; came[m] = n; heapq.heappush(openq, (ng + h(m), m))
        # via
        m = (1 - li, i, j)
        if not isblocked(LAYERS[0], i, j, VIA_D / 2) and not isblocked(LAYERS[1], i, j, VIA_D / 2) and not in_land(i, j):
            ng = g[n] + 1.2
            if ng < g.get(m, 1e9):
                g[m] = ng; came[m] = n; heapq.heappush(openq, (ng + h(m), m))
    return None

def smooth(path, isblocked, dcells, g):
    """string-pull the grid path: straight segments wherever the line of sight stays clear"""
    def visible(a, c):
        if a[0] != c[0]:
            return False
        di, dj = c[1] - a[1], c[2] - a[2]
        n = int(max(abs(di), abs(dj)) * 2) + 1
        for s in range(1, n):
            ii = int(round(a[1] + di * s / n)); jj = int(round(a[2] + dj * s / n))
            cell = (a[0], ii, jj)
            if cell in dcells or g.get(cell, 1) == 0.0:
                continue
            if isblocked(LAYERS[a[0]], ii, jj, W / 2 + 0.04):
                return False
        return True
    out = [path[0]]; p = 0
    while p < len(path) - 1:
        best = p + 1
        if path[p + 1][0] == path[p][0]:
            for k in range(p + 2, min(len(path), p + 500)):
                if path[k][0] != path[p][0]:
                    break
                if visible(path[p], path[k]):
                    best = k
        out.append(path[best]); p = best
    return out

def commit(code, path, box):
    def xy(n): return box[0] + n[1] * STEP, box[1] + n[2] * STEP
    net = b.FindNet(b.GetNetInfo().GetNetItem(code).GetNetname())
    added = 0
    for a, c in zip(path, path[1:]):
        if a[0] != c[0]:
            v = pcbnew.PCB_VIA(b); v.SetPosition(pcbnew.VECTOR2I(F(xy(a)[0]), F(xy(a)[1])))
            v.SetWidth(F(VIA_D)); v.SetDrill(F(VIA_DRILL)); v.SetNetCode(code); v.SetLayerPair(pcbnew.F_Cu, pcbnew.B_Cu); b.Add(v)
        else:
            add_track(xy(a), xy(c), LAYERS[a[0]], code); added += 1
    return added

def add_track(a, c, L, code):
    if math.hypot(a[0] - c[0], a[1] - c[1]) < 1e-6: return
    t = pcbnew.PCB_TRACK(b); t.SetStart(pcbnew.VECTOR2I(F(a[0]), F(a[1]))); t.SetEnd(pcbnew.VECTOR2I(F(c[0]), F(c[1])))
    t.SetWidth(F(W)); t.SetLayer(L); t.SetNetCode(code); b.Add(t)

def main():
  for name in sys.argv[1:]:
      code = b.FindNet(name).GetNetCode()
      for attempt in range(8):
          grp = islands(code)
          if len(grp) <= 1:
              print(name, "connected"); break
          main, others = grp[0], grp[1:]
          small = min(others, key=len)
          res = route(code, small, [it for g_ in grp if g_ is not small for it in g_])
          if not res:
              print(name, "could not route island of", len(small), "items near",
                    [(round(mm(i.GetPosition().x), 2), round(mm(i.GetPosition().y), 2)) for i in small[:3]]); break
          path, box = res
          n = commit(code, path, box)
          print(name, "joined island of", len(small), "items with", n, "segments,", len(path), "cells")
      if len(islands(code)) > 1:
          sys.exit(f"{name} remains disconnected")
  b.Save(PCB)
  print("saved")

if __name__ == "__main__":
    main()
