#!/usr/bin/env python3
"""KiCad python: import a Freerouting session, add outer-layer GND pours, fill all zones, save.
usage: route_import.py in.ses"""
import sys, os, pcbnew
PCB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "pcb", "T2.kicad_pcb")
F = pcbnew.FromMM
b = pcbnew.LoadBoard(PCB)
ok = pcbnew.ImportSpecctraSES(b, sys.argv[1])
if not ok:
    sys.exit(f"Could not import routing session {sys.argv[1]}")
guards = [z for z in b.Zones() if z.GetIsRuleArea() and z.GetZoneName() == "mic-guard"]
for z in guards:          # temporary keep-outs from preroute.py; the routed spacing they enforced stays
    b.Remove(z)
print("removed", len(guards), "mic-guard strips")
gnd = b.FindNet("GND")
for layer in (pcbnew.F_Cu, pcbnew.B_Cu):
    if any(not zone.GetIsRuleArea() and zone.GetNetCode() == gnd.GetNetCode() and zone.IsOnLayer(layer)
           for zone in b.Zones()):
        continue
    z = pcbnew.ZONE(b); z.SetLayer(layer); z.SetNet(gnd); z.SetAssignedPriority(0)
    ol = z.Outline(); ol.NewOutline()
    for px, py in ((100, 100), (180, 100), (180, 180), (100, 180)):
        ol.Append(F(px), F(py))
    z.SetLocalClearance(F(0.25)); z.SetMinThickness(F(0.2))
    z.SetPadConnection(pcbnew.ZONE_CONNECTION_THERMAL); z.SetThermalReliefGap(F(0.25)); z.SetThermalReliefSpokeWidth(F(0.3))
    b.Add(z)
filler = pcbnew.ZONE_FILLER(b)
filler.Fill(b.Zones())
b.Save(PCB)
print("saved")
