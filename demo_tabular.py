"""Writes a SYNTHETIC dataset so you can test stages 3-4 before the real data is ready.
Nothing from this file is a real result: never put these numbers in your presentation."""
import numpy as np
import pandas as pd
import config as C

rng = np.random.default_rng(42)
N = 8000
x, y = rng.uniform(0, 120_000, N), rng.uniform(0, 120_000, N)
slope = np.clip(rng.gamma(2.0, 7.0, N), 0, 60)
elev = rng.normal(900, 300, N)
rain = 700 + 0.35 * elev + rng.normal(0, 120, N)
asp = rng.uniform(0, 2 * np.pi, N)
curv = rng.normal(0, 1, N)
lc = rng.choice(["forest", "shrub", "dev", "agri", "wet", "barren"], N, p=[.45, .25, .1, .1, .05, .05])
clay, sand = rng.normal(25, 8, N), rng.normal(40, 12, N)
fault = rng.exponential(15, N)
quakes = rng.poisson(3, N)

logit = (0.22 * np.maximum(slope - 15, 0)                       # threshold effect (nonlinear)
         + 0.004 * (rain - 800) * (slope / 30)                  # rain x slope interaction
         - 0.9 * ((elev - 900) / 400) ** 2                      # mid-elevation peak (nonlinear)
         + 0.8 * (lc == "barren") - 0.5 * (lc == "dev")
         + 0.01 * (clay - 25) - 0.01 * fault
         + 0.8 * np.sin(x / 18_000))                            # unobserved spatial effect
label = rng.random(N) < 1 / (1 + np.exp(-(logit - np.median(logit))))
df = pd.DataFrame(dict(x=x, y=y, label=label.astype(int), slope=slope, elev=elev,
                       aspect_sin=np.sin(asp), aspect_cos=np.cos(asp), curv=curv,
                       lc_shrub_grass=(lc == "shrub") * 1.0, lc_developed=(lc == "dev") * 1.0,
                       lc_agriculture=(lc == "agri") * 1.0, lc_wetland=(lc == "wet") * 1.0,
                       lc_barren=(lc == "barren") * 1.0, clay=clay, sand=sand, rain=rain,
                       fault_dist_km=fault, quake_count=quakes))
n = min(df.label.sum(), (1 - df.label).sum(), 1500)
df = pd.concat([df[df.label == 1].sample(n, random_state=0), df[df.label == 0].sample(n, random_state=0)])
out = C.PROC / "dataset_demo.csv"
df.sample(frac=1, random_state=0).to_csv(out, index=False)
print(f"Wrote {out} ({len(df)} rows, SYNTHETIC)")
