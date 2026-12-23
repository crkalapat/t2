#!/usr/bin/env python3
"""Netlist checks for T2 (handoff §9.2).
  python3 tools/check_nets.py --baseline   # write tools/baseline_nets.json from current schematic
  python3 tools/check_nets.py              # regression vs baseline + new-net assertions
"""
import json, os, re, subprocess, sys, tempfile, xml.etree.ElementTree as ET
HERE = os.path.dirname(os.path.abspath(__file__))
PCB = os.path.join(HERE, "..", "pcb")
KCLI = os.environ.get("KICAD_CLI", "/Applications/KiCad/KiCad.app/Contents/MacOS/kicad-cli")

def export():
    with tempfile.TemporaryDirectory() as work:
        out = os.path.join(work, "t2.net.xml")
        subprocess.run([KCLI, "sch", "export", "netlist", "--format", "kicadxml", "-o", out, "T2.kicad_sch"],
                       cwd=PCB, check=True, capture_output=True)
        r = ET.parse(out).getroot()
    nets = {}
    for n in r.find("nets"):
        nets[n.get("name")] = [(x.get("ref"), x.get("pin"), x.get("pinfunction") or "") for x in n.findall("node")]
    return nets

def short(name):  # "/Audio_Out/DAC_P" -> "DAC_P"
    return name.rsplit("/", 1)[-1]

def by_short(nets):
    d = {}
    for k, v in nets.items():
        d.setdefault(short(k), []).append((k, v))
    return d

def pinset(nodes):
    return sorted(f"{r}.{p}" for r, p, _ in nodes)

# net, mode ('exact' or 'includes'), pins. Pin forms: R21.? (any pin) | U5.16 | LED2:DIN (pin function)
ASSERT = [
    ("I2C_SCL", "includes", "U5.11 U11.1"),
    ("I2C_SDA", "includes", "U5.12 U11.19"),
    # change A/B: MCLK on IO6 (pin 6), LRCK on IO7 (pin 7), 22R series resistors at the ESP32
    ("I2S_MCLK", "includes", "R29.2 U11.2 U7.5"),
    ("I2S_MCLK_ESP", "exact", "U5.6 R29.1"),
    ("I2S_LRCK", "includes", "R30.2 U11.8 U7.10"),
    ("I2S_LRCK_ESP", "exact", "U5.7 R30.1"),
    ("I2S_BCLK", "includes", "R31.2 U11.6 U7.9"),
    ("I2S_BCLK_ESP", "exact", "U5.10 R31.1"),
    ("I2S_DOUT", "exact", "R32.2 U11.9 TP17.1"),
    ("I2S_DOUT_ESP", "exact", "U5.8 R32.1"),
    # change D: per-mic supply filters
    ("MIC_VDD", "exact", "Q1.3 R17.1 R33.1 R34.1 TP12.1"),
    ("MIC1_VDD", "exact", "R33.2 U6.1 C23.1 C84.1"),
    ("MIC2_VDD", "exact", "R34.2 U8.1 C24.1 C85.1"),
    ("AMP_EN", "exact", "U5.16 U12.1 R21.?"),
    ("ECHO_REF_P", "includes", "R24.? R35.1 C22.2"),     # change C: R35 (DNP) shunt across the pair
    ("ECHO_REF_N", "includes", "R25.? R35.2 C21.2"),
    ("SPK_P", "exact", "FB1.? J1.1 C62.? C64.? TP4.1"),
    ("SPK_N", "exact", "FB2.? J1.2 C63.? C64.? TP5.1"),
    ("+5V", "includes", "U12.6 U13.5 " + " ".join(f"LED{i}:VDD" for i in range(2, 17))),
    ("+3.3VA", "includes", "U11.3 U11.4 U11.11"),
    ("GND", "includes", "U11.5 U11.10 U11.21 U12.7 R20.?"),
    ("LED_DATA", "exact", "U5.34 U13.2 R36.1"),
    ("LED_DIN", "exact", "R26.? LED2:DIN"),
] + [(f"LED_D{i}", "exact", f"LED{i}:DOUT LED{i+1}:DIN") for i in range(2, 16)] + [
    ("LED_DOUT", "exact", "LED16:DOUT TP6.1"),
    # handoff §9.2 listed BTN2=U5.32/BTN3=U5.31; §5 (GPIO38/39) and the existing ESP32 sheet say
    # BTN2 = GPIO38 = U5.31, BTN3 = GPIO39 = U5.32, which is what is asserted here.
    ("BTN2", "exact", "U5.31 SW3.2 R27.?"),
    ("BTN3", "exact", "U5.32 SW4.2 R28.?"),
    ("SPARE_IO1", "exact", "U5.39 TP22.1"),
    ("SPARE_IO21", "exact", "U5.23 TP23.1"),
    ("SPARE_IO42", "exact", "U5.35 TP24.1"),
    # routing swap: left mic U6 -> ES7210 ch2 (pins 19/20), right mic U8 -> ch1 (pins 15/16)
    # review F3: USBLC6 channels swapped (I/O1 = D+, I/O2 = D-)
    ("USB_DP", "exact", "USBC1.A6 USBC1.B6 U1.1 U1.6 U5.14"),
    ("USB_DN", "exact", "USBC1.A7 USBC1.B7 U1.3 U1.4 U5.13"),
    ("CC1_SENSE", "exact", "USBC1.A5 R1.1 R37.1"),          # round 2 F4: 100k between CC and the GPIO
    ("CC1_GPIO", "exact", "R37.2 U5.4"),
    ("CC2_SENSE", "exact", "USBC1.B5 R2.1 R38.1"),
    ("CC2_GPIO", "exact", "R38.2 U5.5"),
    ("MICL_P", "exact", "C26.1 U7.19"),
    ("MICL_N", "exact", "C25.1 U7.20"),
    ("MICR_P", "exact", "C28.1 U7.16"),
    ("MICR_N", "exact", "C27.2 U7.15"),
]

def match(spec, node):
    r, p, f = node
    if ":" in spec:
        ref, fn = spec.split(":")
        f = re.sub(r"_" + re.escape(p) + r"$", "", f)  # KiCad 10 reports pinfunction as NAME_<pin>
        return r == ref and f.upper() == fn.upper()
    ref, pin = spec.rsplit(".", 1)
    return r == ref and (pin == "?" or p == pin)

def run_asserts(nets):
    bs = by_short(nets); ok = True
    for name, mode, pins in ASSERT:
        specs = pins.split()
        cands = bs.get(name, [])
        if len(cands) != 1:
            print(f"FAIL {name}: found {len(cands)} nets named that ({[c[0] for c in cands]})"); ok = False; continue
        full, nodes = cands[0]
        missing = [s for s in specs if not any(match(s, n) for n in nodes)]
        extra = [f"{r}.{p}" for (r, p, f) in nodes if not any(match(s, (r, p, f)) for s in specs)] if mode == "exact" else []
        if missing or extra or (mode == "exact" and len(nodes) != len(specs)):
            ok = False; print(f"FAIL {name}: expected {len(specs)} pins, found {len(nodes)}, missing={missing} extra={extra}")
        else:
            print(f"PASS {name}")
    # R20: one pin GND, other on U11.20
    gnd = dict(by_short(nets)).get("GND", [[None, []]])[0][1]
    ce = [v for k, v in nets.items() if any(r == "U11" and p == "20" for r, p, _ in v)]
    gnd_pins = {p for r, p, _ in gnd if r == "R20"}
    ce_pins = {p for r, p, _ in ce[0] if r == "R20"} if len(ce) == 1 else set()
    if ce_pins | gnd_pins == {"1", "2"} and len(ce_pins) == len(gnd_pins) == 1:
        print("PASS R20 between U11.20 CE and GND")
    else:
        ok = False; print("FAIL R20 between U11.20 CE and GND")
    return ok

def two_pin_report(nets):
    """print both nets of every 2-pin part on new sheets for manual comparison with the tables"""
    pins = {}
    for k, v in nets.items():
        for r, p, f in v: pins.setdefault(r, {})[p] = short(k)
    return pins

CHANGED = {"I2S_MCLK", "I2S_LRCK", "I2S_BCLK", "I2S_DOUT", "MIC_VDD",
           "Net-(U7-MIC1P)", "Net-(U7-MIC1N)", "Net-(U7-MIC2P)", "Net-(U7-MIC2N)", "USB_DP", "USB_DN", "CC1_SENSE", "CC2_SENSE"}   # + mic channel swap, review F3   # rewired on purpose (changes A, B, D)

def regress(nets):
    base = json.load(open(os.path.join(HERE, "baseline_nets.json")))
    cur = {k: set(pinset(v)) for k, v in nets.items()}
    pin2net = {}
    for k, v in cur.items():
        for p in v: pin2net[p] = k
    ok = True
    origins = {}
    for name, pins in base.items():
        # unconnected-* nets are allowed to move (spare GPIO), others must keep all pins together
        if name.startswith("unconnected-") or short(name) in CHANGED:
            continue
        nets_now = {pin2net.get(p) for p in pins}
        if len(nets_now) != 1 or None in nets_now:
            ok = False; print(f"REGRESSION {name}: pins now spread over {nets_now}")
        else:
            current = next(iter(nets_now))
            if current in origins:
                ok = False; print(f"REGRESSION {name} merged with {origins[current]} on {current}")
            origins[current] = name
    for guard in ("MUTE_SENSE",):
        k = next((k for k in base if short(k) == short(guard)), None)
        if k:
            now = next((v for kk, v in cur.items() if short(kk) == short(guard)), set())
            allowed = {"TP12.1"} if short(guard) == "MIC_VDD" else set()  # Phase 4 test pad, no load
            if now - allowed != set(base[k]):
                ok = False; print(f"REGRESSION {guard} changed: base={sorted(base[k])} now={sorted(now)}")
    print("baseline regression:", "PASS" if ok else "FAIL")
    return ok

if __name__ == "__main__":
    nets = export()
    if "--baseline" in sys.argv:
        json.dump({k: pinset(v) for k, v in nets.items()}, open(os.path.join(HERE, "baseline_nets.json"), "w"), indent=1, sort_keys=True)
        print("wrote baseline with", len(nets), "nets"); sys.exit()
    if "--net" in sys.argv:
        for n in sys.argv[sys.argv.index("--net") + 1:]:
            for k, v in by_short(nets).get(n, []): print(k, pinset(v))
        sys.exit()
    a = regress(nets)
    b = run_asserts(nets) if "--regress-only" not in sys.argv else True
    sys.exit(0 if a and b else 1)
