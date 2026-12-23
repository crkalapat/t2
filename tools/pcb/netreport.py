#!/usr/bin/env python3
"""KiCad python: report length / vias / layers for the noise-sensitive nets, and the closest approach of
aggressor nets (LED data, I2S clocks, buck switch node, speaker) to the mic / echo-ref victims."""
import os, sys, math, re
import pcbnew

PCB = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "pcb", "T2.kicad_pcb")
mm = pcbnew.ToMM
b = pcbnew.LoadBoard(PCB)
VICTIM = re.compile(r"MICL|MICR|MIC1_VDD|MIC2_VDD|U7-MIC3|U6-OUT|U8-OUT|ECHO_REF|ES_ADCVREF|ES_VMID|AMP_IN")
AGGR = re.compile(r"LED_D|I2S_|U3-LX|SPK_|AMP_VO")
trk = {}
for t in b.GetTracks():
    trk.setdefault(t.GetNetname(), []).append(t)

def segs(net):
    return [((mm(t.GetStart().x), mm(t.GetStart().y)), (mm(t.GetEnd().x), mm(t.GetEnd().y)), t.GetLayerName())
            for t in trk.get(net, []) if t.GetClass() == "PCB_TRACK"]

def segdist(a, b_, c, d):
    def side(s, e, p):
        return (e[0] - s[0]) * (p[1] - s[1]) - (e[1] - s[1]) * (p[0] - s[0])
    if side(a, b_, c) * side(a, b_, d) < 0 and side(c, d, a) * side(c, d, b_) < 0:
        return 0.0
    def pd(p, s, e):
        dx, dy = e[0] - s[0], e[1] - s[1]; L = dx * dx + dy * dy
        u = 0 if L == 0 else max(0, min(1, ((p[0] - s[0]) * dx + (p[1] - s[1]) * dy) / L))
        return math.hypot(p[0] - s[0] - u * dx, p[1] - s[1] - u * dy)
    return min(pd(a, c, d), pd(b_, c, d), pd(c, a, b_), pd(d, a, b_))

victims = sorted(n for n in trk if VICTIM.search(n))
aggrs = sorted(n for n in trk if AGGR.search(n))
print(f"{'net':32s} {'len mm':>7s} {'vias':>4s} layers")
for n in victims:
    s = segs(n)
    L = sum(math.hypot(e[0] - a[0], e[1] - a[1]) for a, e, _ in s)
    v = sum(1 for t in trk[n] if t.GetClass() == "PCB_VIA")
    print(f"{n:32s} {L:7.1f} {v:4d} {','.join(sorted(set(l for *_, l in s)))}")
print("\nclosest aggressor per victim (same layer, mm):")
for n in victims:
    best = (99, None)
    for a in aggrs:
        for p in segs(n):
            for q in segs(a):
                if p[2] == q[2]:
                    d = segdist(p[0], p[1], q[0], q[1])
                    if d < best[0]:
                        best = (d, a, p[2])
    if best[1]:
        print(f"  {n:32s} {best[0]:5.2f}  {best[1]} on {best[2]}")
