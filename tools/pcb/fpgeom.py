#!/usr/bin/env python3
"""Run with KiCad's python. Dumps footprint geometry (pads per rotation, keep-out box) + netlist to JSON.
usage: fpgeom.py netlist.xml out.json"""
import sys, os, json, xml.etree.ElementTree as ET
import pcbnew
HERE = os.path.dirname(os.path.abspath(__file__))
PCB = os.path.abspath(os.path.join(HERE, "..", "..", "pcb"))
KFP = "/Applications/KiCad/KiCad.app/Contents/SharedSupport/footprints"
mm = pcbnew.ToMM

def libpath(lib):
    return os.path.join(PCB, "lib", "T2.pretty") if lib == "T2" else os.path.join(KFP, lib + ".pretty")

def load(fpid):
    lib, name = fpid.split(":")
    return pcbnew.FootprintLoad(libpath(lib), name)

def geom(fp, rot):
    fp.SetPosition(pcbnew.VECTOR2I(0, 0)); fp.SetOrientationDegrees(rot)
    pads = []
    x0 = y0 = 1e9; x1 = y1 = -1e9
    for p in fp.Pads():
        bb = p.GetBoundingBox()
        pads.append(dict(num=p.GetNumber(), x=mm(p.GetPosition().x), y=mm(p.GetPosition().y),
                         bx0=mm(bb.GetLeft()), by0=mm(bb.GetTop()), bx1=mm(bb.GetRight()), by1=mm(bb.GetBottom()),
                         smd=p.GetAttribute() == pcbnew.PAD_ATTRIB_SMD))
        x0 = min(x0, mm(bb.GetLeft())); y0 = min(y0, mm(bb.GetTop())); x1 = max(x1, mm(bb.GetRight())); y1 = max(y1, mm(bb.GetBottom()))
    cy = fp.GetCourtyard(pcbnew.F_CrtYd)
    if cy.OutlineCount():
        bb = cy.BBox()
        x0 = min(x0, mm(bb.GetLeft())); y0 = min(y0, mm(bb.GetTop())); x1 = max(x1, mm(bb.GetRight())); y1 = max(y1, mm(bb.GetBottom()))
    return dict(pads=pads, box=[x0, y0, x1, y1])

def read_components(net):
    comps = {}
    for c in net.find("components"):
        ref = c.get("ref"); fpid = c.findtext("footprint")
        sp = c.find("sheetpath").get("tstamps"); ts = c.findtext("tstamps") or c.find("tstamps").text
        props = {p.get("name") for p in c.findall("property")}
        comps[ref] = dict(fp=fpid, value=c.findtext("value"), path=sp + ts, sheetname=c.find("sheetpath").get("names"),
                          lcsc=c.findtext("fields/field[@name='LCSC']") or "", dnp="dnp" in props,
                          exclude_bom="exclude_from_bom" in props, exclude_pos="exclude_from_pos_files" in props)
    return comps


if __name__ == "__main__":
    net = ET.parse(sys.argv[1]).getroot()
    comps = read_components(net)
    nets = {}
    for n in net.find("nets"):
        nets[n.get("name")] = [(x.get("ref"), x.get("pin")) for x in n.findall("node")]
    cache = {}
    for ref, c in comps.items():
        if c["fp"] not in cache:
            fp = load(c["fp"])
            cache[c["fp"]] = {str(r): geom(fp, r) for r in (0, 90, 180, 270, 45, 135, 225, 315)}
    json.dump(dict(comps=comps, nets=nets, geom=cache), open(sys.argv[2], "w"), indent=0)
    print("components", len(comps), "nets", len(nets), "footprints", len(cache))
