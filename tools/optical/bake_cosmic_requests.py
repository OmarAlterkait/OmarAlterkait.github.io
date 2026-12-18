"""Record cosmic-muon kernel calls from the site itself (wasm mode; needs Playwright + Chromium).
Serve the repo root first:  python3 -m http.server 8765
python bake_cosmic_requests.py OUT.json
Each cosmic is fired by js/cosmic.js with its call recorder on (__bgOptical.last.debug.cosmic, only with ?debug),
so geometry and chunking live in one place; bake_cosmics.py then runs the recorded calls natively through the
same kernel. The fallback replays a recorded track at the same entry-x fraction of the width on any screen, so
the sideways angle is pinned to a moderate value here (SIDE_DEG) to keep replays on screen on phones too."""
import json, sys, time
from playwright.sync_api import sync_playwright
PLAN = [("thru", 0.2), ("stop", 0.3), ("shower", 0.18), ("bundle", 0.25)]   # one per type: whole tracks, ~400 KB
SIDE_DEG = {"thru": 12, "stop": 8, "shower": -10, "bundle": 6}
EXIT_VH = 1.5    # baked tracks reach the wall 1.5 viewports below the top of the view (shortest, for payload)
MAX_CHUNKS = 40  # chunk calls kept per muon (whole track at EXIT_VH)
C = "__bgOptical.last.debug.cosmic"
out = []
with sync_playwright() as p:
    b = p.chromium.launch(args=["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"])
    pg = b.new_page(viewport={"width": 1440, "height": 900})
    pg.goto("http://127.0.0.1:8765/index.html?bg=wc&debug")
    pg.wait_for_function("window.__bgOptical && __bgOptical.last && __bgOptical.last.debug.kernel() === 'wasm'",
                         timeout=30000)
    for typ, xf in PLAN:
        while True:   # bundles: want 2 muons (payload)
            pg.evaluate(f"() => {{ {C}.clear(); {C}.record(true); {C}.fire('{typ}', "
                        f"{{x: {xf} * innerWidth, exitVh: {EXIT_VH}, side: {SIDE_DEG[typ]} * Math.PI / 180}}); }}")
            if typ != "bundle" or pg.evaluate(f"() => {C}.state().muons") == 2: break
        st = pg.evaluate(f"() => {C}.state()")
        time.sleep(st["L"] * st["pitch"] / 300 + (2.5 if typ == "stop" else 0.5))   # until every chunk is requested
        r = pg.evaluate(f"() => {C}.recorded()")
        r["vw"] = pg.evaluate("() => innerWidth")
        keep, cnt = [], {}
        for c in r["calls"]:
            if c["kind"] == "chunk":
                cnt[c["mi"]] = cnt.get(c["mi"], 0) + 1
                if cnt[c["mi"]] > MAX_CHUNKS and r["type"] != "stop": continue
            keep.append(c)
        r["calls"] = keep
        out.append(r)
        print(typ, len(keep), "calls")
    b.close()
json.dump(out, open(sys.argv[1], "w"))
