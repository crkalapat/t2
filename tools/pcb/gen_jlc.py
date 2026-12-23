#!/usr/bin/env python3
"""KiCad python: write JLCPCB BOM + CPL straight from the board's footprint fields (no plugin cache).
Per-part centroid/rotation corrections are carried over from a previous JLC-plugin CPL export: the correction for
each reference = old plugin CPL - old board footprint position/rotation. New parts get no correction.
usage: gen_jlc.py old_board.kicad_pcb old_CPL.csv out_dir"""
import sys, os, csv, collections, math
import pcbnew
PCB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "pcb", "T2.kicad_pcb")
mm = pcbnew.ToMM
old_b = pcbnew.LoadBoard(sys.argv[1])
old_cpl = {r["Designator"]: r for r in csv.DictReader(open(sys.argv[2]))}
out = sys.argv[3]
delta = {}
def part_key(fp):
    return (fp.GetReference(), fp.GetFPIDAsString(), fp.GetFieldText("LCSC") if fp.HasField("LCSC") else "")

for fp in old_b.GetFootprints():
    r = old_cpl.get(fp.GetReference())
    if not r: continue
    delta[part_key(fp)] = (float(r["Mid X"]) - mm(fp.GetPosition().x), -float(r["Mid Y"]) - mm(fp.GetPosition().y),
                           fp.GetOrientationDegrees(), fp.IsFlipped(), float(r["Rotation"]) - fp.GetOrientationDegrees())
b = pcbnew.LoadBoard(PCB)
bom = collections.OrderedDict(); cpl = []
for fp in sorted(b.GetFootprints(), key=lambda f: f.GetReference()):
    ref = fp.GetReference()
    lcsc = fp.GetFieldText("LCSC") if fp.HasField("LCSC") else ""
    if fp.IsDNP() or (fp.IsExcludedFromBOM() and fp.IsExcludedFromPosFiles()):
        continue
    if not lcsc.strip():
        sys.exit(f"{ref} is included in assembly but has no LCSC part number")
    pkg = fp.GetFPID().GetLibItemName().wx_str() if hasattr(fp.GetFPID().GetLibItemName(), "wx_str") else str(fp.GetFPID().GetLibItemName())
    if not fp.IsExcludedFromBOM():
        k = lcsc
        e = bom.setdefault(k, dict(Comment=fp.GetValue(), Designator=[], Footprint=pkg, LCSC=lcsc))
        e["Designator"].append(ref)
    if not fp.IsExcludedFromPosFiles():
        angle = fp.GetOrientationDegrees()
        dx, dy, old_angle, old_flipped, dr = delta.get(part_key(fp), (0., 0., angle, fp.IsFlipped(), 0.))
        a = math.radians(old_angle)
        local_x = dx * math.cos(a) - dy * math.sin(a)
        local_y = dx * math.sin(a) + dy * math.cos(a)
        if old_flipped != fp.IsFlipped():
            local_y = -local_y
            dr = -dr
        a = math.radians(angle)
        dx = local_x * math.cos(a) + local_y * math.sin(a)
        dy = -local_x * math.sin(a) + local_y * math.cos(a)
        # T2-library footprints are EasyEDA/LCSC imports: JLC's models already match them at 0 deg, so the old
        # plugin's name-based rotation fixes (SOT-23 +270, VSSOP +180, ...) only apply to KiCad-standard footprints.
        if str(fp.GetFPID().GetLibNickname()) == "T2":
            dr = 0.0
        rot = (fp.GetOrientationDegrees() + dr) % 360
        if rot > 270.0001: rot -= 360
        cpl.append(dict(Designator=ref, Val=fp.GetValue(), Package=pkg, **{"Mid X": round(mm(fp.GetPosition().x) + dx, 6),
                   "Mid Y": round(-(mm(fp.GetPosition().y) + dy), 6)}, Rotation=round(rot, 1), Layer="bottom" if fp.IsFlipped() else "top"))
os.makedirs(out, exist_ok=True)
with open(os.path.join(out, "BOM-T2.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["Comment", "Designator", "Footprint", "LCSC", "Quantity"])
    for e in bom.values():
        w.writerow([e["Comment"], ",".join(e["Designator"]), e["Footprint"], e["LCSC"], len(e["Designator"])])
with open(os.path.join(out, "CPL-T2.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["Designator", "Val", "Package", "Mid X", "Mid Y", "Rotation", "Layer"]); w.writeheader(); w.writerows(cpl)
print(f"BOM lines {len(bom)}, placements {sum(len(e['Designator']) for e in bom.values())}, CPL rows {len(cpl)}")
print("parts with no carried-over correction:", [c["Designator"] for c in cpl if part_key(b.FindFootprintByReference(c["Designator"])) not in delta])
