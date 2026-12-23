#!/usr/bin/env python3
"""Run with KiCad's python. Builds pcb/T2.kicad_pcb from geom.json + placement.json:
outline (80 mm rounded square), 37 mm speaker hole, 4 copper layers, footprints linked to the schematic,
nets, M2 mounting holes, GND planes. usage: T2_BASE_PCB=base_nofp.kicad_pcb python apply.py geom.json placement.json"""
import sys, os, json, math, tempfile, subprocess, shutil
import xml.etree.ElementTree as ET
import pcbnew
from fpgeom import read_components

HERE = os.path.dirname(os.path.abspath(__file__))
PCB = os.path.abspath(os.path.join(HERE, "..", "..", "pcb"))
KFP = "/Applications/KiCad/KiCad.app/Contents/SharedSupport/footprints"
G = json.load(open(sys.argv[1])); P = json.load(open(sys.argv[2]))
assembly_fields = ("lcsc", "dnp", "exclude_bom", "exclude_pos")
legacy = {ref for ref, c in G["comps"].items() if any(key not in c for key in assembly_fields)}
if legacy:
    cli = os.environ.get("KICAD_CLI") or shutil.which("kicad-cli") or "/Applications/KiCad/KiCad.app/Contents/MacOS/kicad-cli"
    with tempfile.TemporaryDirectory() as work:
        xml = os.path.join(work, "assembly.xml")
        subprocess.run([cli, "sch", "export", "netlist", "--format", "kicadxml", "-o", xml, "T2.kicad_sch"],
                       cwd=PCB, check=True)
        current = read_components(ET.parse(xml).getroot())
    for ref in legacy:
        old = G["comps"][ref]
        if ref not in current or any(old[key] != current[ref][key] for key in ("path", "value", "fp")):
            sys.exit(f"{ref} changed since geometry export. Regenerate the geometry with fpgeom.py")
        old.update({key: current[ref][key] for key in assembly_fields})
V = lambda x, y: pcbnew.VECTOR2I(pcbnew.FromMM(x), pcbnew.FromMM(y))
F = pcbnew.FromMM

def _libpath(lib):
    return os.path.join(PCB, "lib", "T2.pretty") if lib == "T2" else os.path.join(KFP, lib + ".pretty")
PRE = {}
for _ref, _c in G["comps"].items():
    _lib, _name = _c["fp"].split(":")
    PRE[_ref] = pcbnew.FootprintLoad(_libpath(_lib), _name)
PRE_MH = [pcbnew.FootprintLoad(os.path.join(KFP, "MountingHole.pretty"), "MountingHole_2.2mm_M2") for _ in P["mount"]]
BASE = os.environ.get("T2_BASE_PCB", "/private/tmp/claude-501/s/220037300499/scratchpad/base_nofp.kicad_pcb")
if not os.path.isfile(BASE):
    sys.exit("Set T2_BASE_PCB to the schematic-update board template before running apply.py")
board = pcbnew.LoadBoard(BASE)
board.SetCopperLayerCount(4)

# ---------------------------------------------------------------- outline + hole
b = P["board"]; x0, y0, w, r = b["x0"], b["y0"], b["w"], b["r"]
def seg(a, c):
    s = pcbnew.PCB_SHAPE(board, pcbnew.SHAPE_T_SEGMENT); s.SetStart(V(*a)); s.SetEnd(V(*c))
    s.SetLayer(pcbnew.Edge_Cuts); s.SetWidth(F(0.05)); board.Add(s)
def arc(a, m, c):
    s = pcbnew.PCB_SHAPE(board, pcbnew.SHAPE_T_ARC); s.SetArcGeometry(V(*a), V(*m), V(*c))
    s.SetLayer(pcbnew.Edge_Cuts); s.SetWidth(F(0.05)); board.Add(s)
x1, y1 = x0 + w, y0 + w
seg((x0 + r, y0), (x1 - r, y0)); seg((x1, y0 + r), (x1, y1 - r)); seg((x1 - r, y1), (x0 + r, y1)); seg((x0, y1 - r), (x0, y0 + r))
k = r * (1 - 1 / math.sqrt(2))
arc((x1 - r, y0), (x1 - k, y0 + k), (x1, y0 + r)); arc((x1, y1 - r), (x1 - k, y1 - k), (x1 - r, y1))
arc((x0 + r, y1), (x0 + k, y1 - k), (x0, y1 - r)); arc((x0, y0 + r), (x0 + k, y0 + k), (x0 + r, y0))
cx, cy = b.get("hx", x0 + w / 2), b.get("hy", y0 + w / 2)   # speaker hole centre
hole = pcbnew.PCB_SHAPE(board, pcbnew.SHAPE_T_CIRCLE); hole.SetCenter(V(cx, cy)); hole.SetEnd(V(cx + b["hole_r"], cy))
hole.SetLayer(pcbnew.Edge_Cuts); hole.SetWidth(F(0.05)); board.Add(hole)
txt = pcbnew.PCB_TEXT(board); txt.SetText("T2 v2.0 EVT"); txt.SetPosition(V(cx, cy + b["hole_r"] + 3))
txt.SetLayer(pcbnew.B_SilkS); txt.SetMirrored(True); txt.SetTextSize(V(1.0, 1.0)); board.Add(txt)

# ---------------------------------------------------------------- nets
netobj = {}
for name in G["nets"]:
    n = pcbnew.NETINFO_ITEM(board, name); board.Add(n); netobj[name] = n
pin_net = {(r_, p_): n for n, nodes in G["nets"].items() for r_, p_ in nodes}

# ---------------------------------------------------------------- footprints
def libpath(lib):
    return os.path.join(PCB, "lib", "T2.pretty") if lib == "T2" else os.path.join(KFP, lib + ".pretty")

for ref, c in G["comps"].items():
    lib, name = c["fp"].split(":")
    fp = PRE[ref]
    fp.SetFPID(pcbnew.LIB_ID(lib, name))
    fp.SetReference(ref); fp.SetValue(c["value"])
    fp.SetPath(pcbnew.KIID_PATH(c["path"]))
    sn = c["sheetname"]
    try:
        fp.SetSheetname(sn.strip("/")); fp.SetSheetfile(sn.strip("/").lower() + ".kicad_sch")
    except Exception:
        pass
    x, y, rot = P["placed"][ref]
    board.Add(fp)
    if c["lcsc"]:
        fp.SetField("LCSC", c["lcsc"])
        fp.GetField("LCSC").SetVisible(False)
    fp.SetDNP(c["dnp"])
    fp.SetExcludedFromBOM(c["exclude_bom"] or c["dnp"])
    fp.SetExcludedFromPosFiles(c["exclude_pos"] or c["dnp"])
    fp.SetPosition(V(x, y)); fp.SetOrientationDegrees(rot)
    for pad in fp.Pads():
        n = pin_net.get((ref, pad.GetNumber()))
        if n:
            pad.SetNet(netobj[n])
    rt = fp.Reference(); rt.SetTextSize(V(0.8, 0.8)); rt.SetTextThickness(F(0.12))
    if ref[0] in "CRL" and not ref.startswith("LED") or ref.startswith("LED") or ref.startswith("FB") or ref.startswith("D"):
        rt.SetVisible(False)
    fp.Value().SetVisible(False)
    if ref.startswith("TP"):
        fp.SetExcludedFromBOM(True); fp.SetExcludedFromPosFiles(True)
    if ref in ("USBC1", "U11", "U7", "U5", "U12"):
        fp.SetLocalZoneConnection(pcbnew.ZONE_CONNECTION_FULL)   # solid GND to EP / shell
    if ref == "USBC1":
        fp.SetLocalClearance(F(0.09))      # EasyEDA USB-C pads sit 0.10 mm apart; JLC 4-layer does 0.09
for i, (mx, my) in enumerate(P["mount"], 1):
    fp = PRE_MH[i - 1]
    fp.SetFPID(pcbnew.LIB_ID("MountingHole", "MountingHole_2.2mm_M2"))
    fp.SetReference(f"H{i}"); fp.SetValue("M2"); fp.SetBoardOnly(True)
    fp.SetExcludedFromBOM(True); fp.SetExcludedFromPosFiles(True)
    board.Add(fp); fp.SetPosition(V(mx, my))
    fp.Reference().SetVisible(False)

# ---------------------------------------------------------------- planes
def zone(layer, netname, prio, clearance=0.25, minw=0.2):
    z = pcbnew.ZONE(board); z.SetLayer(layer); z.SetNet(netobj[netname]); z.SetAssignedPriority(prio)
    ol = z.Outline(); ol.NewOutline()
    for px, py in ((x0, y0), (x1, y0), (x1, y1), (x0, y1)):
        ol.Append(F(px), F(py))
    z.SetLocalClearance(F(clearance)); z.SetMinThickness(F(minw))
    z.SetPadConnection(pcbnew.ZONE_CONNECTION_THERMAL); z.SetThermalReliefGap(F(0.25)); z.SetThermalReliefSpokeWidth(F(0.3))
    z.SetIsFilled(False); board.Add(z); return z
zone(pcbnew.In1_Cu, "GND", 0)
# In2: solid GND as well (change E) - both signal layers sit on unbroken ground; supplies are routed as
# traces / pours on the outer layers.
zone(pcbnew.In2_Cu, "GND", 0)
# keep tracks and vias 1.2 mm away from the speaker hole (the enclosure's speaker cup passes through it)
ka = pcbnew.ZONE(board); ka.SetIsRuleArea(True); ka.SetLayerSet(pcbnew.LSET.AllCuMask())
ka.SetDoNotAllowTracks(True); ka.SetDoNotAllowVias(True); ka.SetDoNotAllowPads(False); ka.SetDoNotAllowZoneFills(False)
ka.SetDoNotAllowFootprints(False); ka.SetZoneName("speaker-hole keep-out")
_ol = ka.Outline(); _ol.NewOutline()
for _k in range(72):
    _a = 2 * math.pi * _k / 72
    _ol.Append(F(cx + (b["hole_r"] + 1.2) * math.cos(_a)), F(cy + (b["hole_r"] + 1.2) * math.sin(_a)))
board.Add(ka)
if not os.environ.get("T2_NO_OUTER_ZONES"):
    zone(pcbnew.F_Cu, "GND", 0)
    zone(pcbnew.B_Cu, "GND", 0)
for _l in (pcbnew.In1_Cu, pcbnew.In2_Cu):
    board.SetLayerType(_l, pcbnew.LT_POWER)

with tempfile.TemporaryDirectory(dir=PCB) as temp:
    built = os.path.join(temp, "T2.kicad_pcb")
    if not pcbnew.SaveBoard(built, board):
        sys.exit("Could not save the generated board")
    os.replace(built, os.path.join(PCB, "T2.kicad_pcb"))
print("saved", len(board.GetFootprints()), "footprints,", board.GetNetCount(), "nets")
