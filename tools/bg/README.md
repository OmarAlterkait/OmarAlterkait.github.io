# Background event generation

Produces the interaction and cosmic-muon pool in `assets/bg/` from a JAXTPC
("doraemon") simulation production. Requires numpy, h5py, hdf5plugin and
matplotlib (for preview PNGs). Run from a scratch working directory, not
from the repo: outputs go to `./out` and `./candidates`.

Inputs (constants at the top of each script):

- `STEP` - step file of the production, on S3DF under
  `/sdf/data/neutrino/doraemon/pixel_test_00_00_02/`
- `LABL` - matching label file, expected at
  `dataset/labl/sim_pixel_labl_0000.h5` relative to the working directory

Steps:

1. `scan_interactions.py` - ranks (event, interaction) pairs by track
   multiplicity and shape; writes previews to `candidates/`.
2. `extract_bg.py --evt E --int I --outdir out --name bg_event_<k>` - bakes
   one interaction (k = 0, 1, ...). Writes `.bin`, `.json` and a preview PNG.
3. `extract_cosmics.py` - bakes the longest primary muons as
   `out/bg_cosmic_*.bin` plus `out/bg_cosmics.json`.
4. `build_manifest.py out bg_events.json` - merges the metadata.
5. Copy `out/*.bin` (not the previews or per-event JSON) and
   `bg_events.json` into `assets/bg/`.

The record format (8 bytes/point) is documented in `extract_bg.py` and at
the top of `js/bg-drift.js`.
