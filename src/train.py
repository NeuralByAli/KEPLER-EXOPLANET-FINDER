"""Train on two views of each Kepler signal. Run from the project directory."""
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]

import copy
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, confusion_matrix)
from sklearn.linear_model import LogisticRegression
from scipy.stats import binned_statistic


def fold(time, period, epoch):
    return (time - epoch + period/2) % period - period/2


def views(curve, row):
    time, flux = curve
    phase = fold(time, row.koi_period, row.koi_time0bk)
    # Remove slow trends with a moving median of roughly two days.
    trend = pd.Series(flux).rolling(97, center=True, min_periods=1).median().to_numpy()
    ppm = (flux / trend - 1) * 1e6
    result = []
    for width in [min(row.koi_duration/12, row.koi_period/2), row.koi_period/2]:
        bins = binned_statistic(phase, ppm, 'median', bins=64, range=(-width,width))[0]
        good = np.flatnonzero(np.isfinite(bins))
        if len(good) < 12:
            raise ValueError('Insufficient phase coverage')
        result.append(np.interp(np.arange(64), good, bins[good]))
    return np.array(result)


def model():
    return nn.Sequential(
        nn.Conv1d(2, 12, 5, padding=2), nn.ReLU(), nn.MaxPool1d(2),
        nn.Conv1d(12, 16, 5, padding=2), nn.ReLU(), nn.MaxPool1d(2),
        nn.Flatten(), nn.Linear(256, 24), nn.ReLU(), nn.Dropout(.25),
        nn.Linear(24, 1), nn.Flatten(0))


def score(y, p):
    pred = (p >= .5).astype(int)
    return dict(accuracy=accuracy_score(y,pred), precision=precision_score(y,pred,zero_division=0),
                recall=recall_score(y,pred), f1=f1_score(y,pred),
                auc=roc_auc_score(y,p), **dict(zip(['tn','fp','fn','tp'],confusion_matrix(y,pred).ravel())))


def run():
    torch.manual_seed(42)
    torch.set_num_threads(1)
    catalog = pd.read_csv(ROOT / "data/raw/koi.csv").set_index('kepoi_name')
    features = {}
    with np.load(ROOT / "data/raw/curves.npz") as curves:
        for key in sorted(curves.files):
            try:
                features[key] = views(curves[key], catalog.loc[key])
            except ValueError as error:
                print(key,error)
    df = catalog.loc[list(features)].copy()
    assert df.kepid.is_unique
    raw = np.stack(list(features.values()))
    x = torch.tensor(np.arcsinh(raw/100), dtype=torch.float32)
    y = torch.tensor((df.koi_disposition == 'CONFIRMED').values, dtype=torch.float32)
    train, hold = train_test_split(np.arange(len(y)), test_size=.4, random_state=42, stratify=y)
    val, test = train_test_split(hold, test_size=.5, random_state=42, stratify=y[hold])
    net = model()
    opt = torch.optim.Adam(net.parameters(), lr=.003, weight_decay=.0001)
    loss = nn.BCEWithLogitsLoss()
    best = np.inf
    for epoch in range(60):
        net.train()
        for ids in torch.tensor(train)[torch.randperm(len(train))].split(32):
            opt.zero_grad()
            loss(net(x[ids]), y[ids]).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            error = loss(net(x[val]), y[val]).item()
            if error < best:
                best, weights, chosen = error, copy.deepcopy(net.state_dict()), epoch+1
    net.load_state_dict(weights)
    torch.save(weights,ROOT / "models/cnn.pt")
    with torch.no_grad():
        p = net(x).sigmoid().numpy()
    depth = -np.median(raw[:,0,28:36],axis=1,keepdims=True)
    d = np.arcsinh(depth/100)
    baseline = LogisticRegression().fit(d[train], y[train].numpy())
    b = baseline.predict_proba(d)[:,1]
    df['split'] = 'train'
    df.loc[df.index[val],'split'] = 'validation'
    df.loc[df.index[test],'split'] = 'test'
    df['cnn_score'], df['depth_score'] = p,b
    df.to_csv(ROOT / "results/predictions.csv")
    np.save(ROOT / "data/processed/views.npy",raw)
    metrics = pd.DataFrame({name:score(y[test].numpy(), prob[test])
                            for name,prob in [('CNN',p),('Depth',b)]}).T
    metrics.to_csv(ROOT / "results/metrics.csv")
    print('Best epoch',chosen)
    print(pd.crosstab(df.split,df.koi_disposition))
    print(metrics.round(3))


if __name__ == '__main__':
    run()
