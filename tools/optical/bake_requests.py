"""Sample event requests from the site itself, so topology sampling lives in one place (js/optical.js).
The hook (__bgOptical.last.debug) exists only with ?debug in the URL.
Serve the repo root first:  python3 -m http.server 8765   (needs Playwright + Chromium)
python bake_requests.py OUT.json"""
import json, sys
from playwright.sync_api import sync_playwright
plan = [(t, z) for t in ("mu", "e", "pi0", "mupi", "three", "steep") for z in (8.0, 13.0)]
with sync_playwright() as p:
    b = p.chromium.launch(); pg = b.new_page()
    pg.goto("http://127.0.0.1:8765/index.html?bg=wc&debug")
    pg.wait_for_function("window.__bgOptical && __bgOptical.last && __bgOptical.last.debug.kernel() === 'wasm'")
    reqs = [pg.evaluate(f"__bgOptical.last.debug.bakeRequest('{t}', {z})") for t, z in plan]
    b.close()
json.dump(reqs, open(sys.argv[1], "w"))
print(len(reqs), "requests")
