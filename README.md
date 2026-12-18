# omaralterkait.github.io

Personal website of Omar Alterkait, served by GitHub Pages at
[omaralterkait.github.io](https://omaralterkait.github.io/).
Plain HTML/CSS/JS, no build step.

## Layout

- `index.html` - main page: about, research, news, publications, talks
- `contact.html` - contact page
- `css/style.css` - styling (dark theme; CSS variables at the top)
- `js/main.js` - mobile nav toggle and email de-obfuscation
- `js/bg-drift.js` - WebGL background with two detector modes, one picked
  at random on each page load and switchable with the "Detector" buttons
  in the caption under the sensor plane at the page end. LArTPC: click to spawn a simulated neutrino
  interaction that drifts down onto the sensor plane at the bottom of the
  page. Water Cherenkov: click to light Cherenkov rings on a wall of PMTs
  behind the page (`js/optical.js` and `js/cosmic.js`, loaded only in that
  mode). Both have ambient dots and occasional cosmic muons. On pages without a `#detector`
  element it shows only the ambient dots. `?bg=tpc` or `?bg=wc` forces a mode;
  `?debug` exposes test hooks (`__bgOptical.last.debug`).
- `js/optical.js`, `js/cosmic.js`, `js/photon-worker.js` - the water
  Cherenkov mode (click events, cosmic muons, kernel worker): a tallymap
  kernel compiled to WebAssembly simulates the photons in a Web Worker
- `assets/bg/` - background event pool (`bg_events.json` + `.bin` files)
- `assets/optical/` - water Cherenkov kernel (`photon.wasm`,
  `photon-meta.json`) and precomputed fallback events (`events.json`,
  `cosmics.json`)
- `assets/img/omar.jpg` - headshot (also the link-preview image)
- `assets/Omar_Alterkait_CV.pdf` - CV PDF, rebuilt from `cv/` on every deploy
- `cv/` - CV source (`cv.tex`, `res.cls`); not served on the site
- `tools/bg/` - scripts that generate `assets/bg/` (see its README)
- `tools/optical/` - kernel source and build/bake scripts for
  `assets/optical/` (see its README)
- `scripts/check-deploy.sh` - checks whether a commit is live

## Deploying

Pushing to `main` runs `.github/workflows/pages.yml`, which:

1. replaces `__BUILD__` in `index.html`, `contact.html` and
   `js/bg-drift.js` with the short commit SHA, so asset URLs change on each
   deploy and browsers don't serve stale CSS/JS;
2. appends a `<!-- deployed: <sha> -->` stamp to `index.html`;
3. builds `cv/cv.tex` into `assets/Omar_Alterkait_CV.pdf` (on a LaTeX
   error it warns and keeps the committed PDF) and drops `cv/` from the
   published files;
4. deploys (retrying up to three times), then polls the live site until it
   serves that stamp.

`scripts/check-deploy.sh [sha]` reports the workflow result and whether
the live site is serving that commit.

Keep the literal `?v=__BUILD__` on any new CSS/JS/asset URL that should be
cache-busted. `js/optical.js`, `js/cosmic.js` and `js/photon-worker.js` take the build tag
from `js/bg-drift.js` at run time, so they need no `__BUILD__` of their own. Previewing locally (`python3 -m http.server`) works as is.
