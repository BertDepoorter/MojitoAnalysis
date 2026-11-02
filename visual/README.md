# Mojito EMRI Explorer

Interactive page for the 8 Mojito-Light EMRI bricks. It shows the source parameters with validation
checks, the TDI time series, the frequency-domain signal against the noise, a spectrogram with FEW
trajectory tracks, and MCMC chain diagnostics.

The page is fully static (no server-side code), so it runs identically locally and on GitLab Pages.

```bash
conda activate few_env
python fetch_data.py      # once; needs .env with LISA_CONSORTIUM_NAME / LISA_CONSORTIUM_KEY
python build.py           # once; ~1 min per source; writes data/ (--force to rebuild, --sources 0 3 to select)
python precompute.py      # once; TD envelope levels + FEW tracks (injection, posterior median, 30 draws) into data/
python serve.py           # static server at http://127.0.0.1:8765  (file:// does not work: the page fetches data/)
```

Deployment: `data/` and `vendor/` (KaTeX, Plotly, fonts; no CDN access needed) are committed;
`../.gitlab-ci.yml` copies `index.html app.js style.css vendor data` into `public/` for GitLab Pages.

Conventions:
- Noise: one-sided Mojito `noise_estimates`, averaged over days, from the instrument-noise brick.
- FFT: $\tilde d=\Delta t\,\mathrm{rfft}(w\,d)$ with a Tukey window, α = 0.01. This is the same inner product as `PE_validation.py`.
- Spectrogram: the one-sided signal PSD, not whitened.
- Tracks: $f_{mkn}=|m f_\phi+n f_r|$ formed in the browser from precomputed $f_\phi(t), f_r(t)$ (FEW trajectory module only). Any $(m,n)$ can be shown; defaults are 200 and 201.
- Time domain: min/max envelopes at 1024- and 128-sample bins (2560 s, 320 s); raw samples are not shipped.
  Trajectory $t=0$ is the catalog reference time, 850.5 s before the first L1 sample (bricks downsampled from 4 Hz). SSB frame, no LISA Doppler.
- Chains: the coldest temperature only, truncated to the filled iterations. Thinning is by $\lceil\tau_{\max}\rceil$ after burn-in.
