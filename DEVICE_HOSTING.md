# Running the published RetinaScreen page

The website is published as a static GitHub Pages page. The model remains on the project owner's Windows computer.

## Start a screening session

1. Update the local repository to its latest `main` branch.
2. Make sure `artifacts/checkpoints/best_model.pt` exists locally. Model checkpoints are excluded from Git.
3. Open PowerShell in the repository folder and run:

   ```powershell
   .\run_local.ps1
   ```

4. The script starts a small local API, creates a temporary Cloudflare tunnel, and opens the published GitHub Pages site already connected to that session.
5. Leave the computer on, online, and keep the processes running while the website is in use. Run `.stop_local.ps1` to end the session.

The website accepts JPEG and PNG images up to 15 MB. Images are processed in memory and are not written to disk by the API. The public tunnel URL and session key are temporary; share only the page URL opened by the launcher, and stop the session when finished. Quick Tunnels are for demos, not production.

Do not use identifiable or real patient images. Screening results, scores, and Grad-CAM maps are educational research outputs only and are not clinical advice.

## What runs where

- GitHub Pages serves `web/index.html`.
- The Windows computer runs `local_api.py`, EfficientNet-B0, and Grad-CAM using the ignored local checkpoint.
- The browser sends image bytes through the encrypted Cloudflare Tunnel to the local API. The API returns the five scores and an explanation image.
- The shared page address works only while this computer's local API and temporary tunnel are running.
