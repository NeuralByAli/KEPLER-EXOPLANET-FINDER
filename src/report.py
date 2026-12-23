"""Pack Kepler measurements and trained CNN parameters for offline inference."""
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]

import json
import numpy as np
import pandas as pd
import torch

df = pd.read_csv(ROOT / "results/predictions.csv")
views = np.load(ROOT / "data/processed/views.npy")
weights = torch.load(ROOT / "models/cnn.pt", map_location="cpu", weights_only=True)
rows = []
with np.load(ROOT / "data/raw/curves.npz") as archive:
    for i, r in df[df.split=="test"].iterrows():
        time, flux = archive[r.kepoi_name]
        rel = (flux/np.median(flux)-1)*1e6
        rows.append(dict(name=r.kepoi_name, kic=int(r.kepid), planet=r.koi_disposition=="CONFIRMED",
                         period=r.koi_period, duration=r.koi_duration, epoch=r.koi_time0bk,
                         ref=r.cnn_score, views=views[i].tolist(),
                         time=time.round(6).tolist(), flux=rel.round(1).tolist()))
rows.sort(key=lambda r:r['name']!='K00782.01')
def pack(obj):
    return json.dumps(obj,allow_nan=False,separators=(',',':'))
page=(ROOT / "dashboard/template.html").read_text(encoding='utf8')
(ROOT / "dashboard/Mission-Control.html").write_text(page.replace('ROWS_HERE',pack(rows)).replace(
    'WEIGHTS_HERE', pack({k:v.tolist() for k,v in weights.items()})),encoding='utf8')
