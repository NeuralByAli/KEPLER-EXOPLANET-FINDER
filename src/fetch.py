"""Build a balanced Kepler Q2 pilot dataset."""
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]

from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import urllib.request, urllib.error
import pandas as pd
import numpy as np
from astropy.io import fits

def fetch(row):
    star = f'{row.kepid:09d}'
    path = f'{star[:4]}/{star}/kplr{star}-2009259160929_llc.fits'
    for base in ['https://stpubdata.s3.amazonaws.com/kepler/public/lightcurves/',
                 'https://archive.stsci.edu/missions/kepler/lightcurves/']:
        try:
            response = urllib.request.urlopen(base + path, timeout=20)
            with fits.open(BytesIO(response.read())) as hd:
                if hd[0].header['KEPLERID'] != row.kepid or hd[0].header['QUARTER'] != 2:
                    raise ValueError('wrong observation')
                data = hd[1].data
                t, f = data['TIME'], data['PDCSAP_FLUX']
                good = np.isfinite(t+f) & (data['SAP_QUALITY']==0)
                if good.sum() < 2500:
                    return None
                return np.array([t[good], f[good]], dtype='float64')
        except (OSError, ValueError, KeyError) as e:
            error = str(e)
    print(star, error[:80], flush=True)
    return None

if __name__ == '__main__':
    df = pd.read_csv(ROOT / "data/raw/koi.csv")
    df = df[df.koi_period.between(1,15) & df.koi_duration.between(1,10)
            & df.koi_time0bk.notna() & df.koi_disposition.isin(['CONFIRMED','FALSE POSITIVE'])]
    df = df.sort_values('kepoi_name').drop_duplicates('kepid')
    df = df.groupby('koi_disposition').sample(n=180, random_state=42).sample(frac=1,random_state=42)
    curves = {}
    with ThreadPoolExecutor(8) as pool:
        for i,(key, curve) in enumerate(zip(df.kepoi_name,pool.map(fetch,df.itertuples()))):
            if curve is not None:
                curves[key] = curve
            if i%40==39:
                print(i+1,len(curves),flush=True)
                np.savez(ROOT / "data/raw/curves.npz", **curves)
    np.savez(ROOT / "data/raw/curves.npz", **curves)
