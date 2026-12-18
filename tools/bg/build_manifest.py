#!/usr/bin/env python3
"""Merge per-event metadata into the site's background manifest.

Reads <outdir>/bg_event_<i>.json (from extract_bg.py, i = 0, 1, ...) and
<outdir>/bg_cosmics.json (from extract_cosmics.py) and writes
assets/bg/bg_events.json in the format js/bg-drift.js loads.

Usage: build_manifest.py [outdir] [manifest_path]
"""
import json
import os
import sys

outdir = sys.argv[1] if len(sys.argv) > 1 else 'out'
dest = sys.argv[2] if len(sys.argv) > 2 else 'bg_events.json'

events = []
i = 0
while os.path.exists(os.path.join(outdir, f'bg_event_{i}.json')):
    m = json.load(open(os.path.join(outdir, f'bg_event_{i}.json')))
    events.append({'file': f'bg_event_{i}.bin', 'n': m['n'],
                   'event': m['event'], 'interaction': m['interaction']})
    i += 1

cpath = os.path.join(outdir, 'bg_cosmics.json')
cosmics = json.load(open(cpath)) if os.path.exists(cpath) else []

manifest = {
    'events': events,
    'source': 'JAXTPC doraemon pixel_test_00_00_02 run_0027575715',
    'colormap': 'hsl(track-golden-ratio-hash, 0.78, 0.55)',
    'cosmics': cosmics,
    'record': '8B: px i16, py i16, depth u8, form u8, hue u8, de u8',
}
with open(dest, 'w') as f:
    json.dump(manifest, f, indent=1)
print(f'wrote {dest}: {len(events)} events, {len(cosmics)} cosmics')
