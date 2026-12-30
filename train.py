"""CPU training. Only validation scores are used for selection."""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from metrics import b, q, valid, z
from prepare import data_seq, out, sites

res = Path("results")
tr = np.flatnonzero((z["b"] == 0) & np.isfinite(z["y"]).all(1))
va = (b == 1) & valid
idx = np.flatnonzero(q)
raw = np.load(out / "X.npy")
phase = (z["i"][:, None] + np.arange(1, 17)) % 96 * np.pi / 48
X = np.column_stack([raw, np.sin(phase), np.cos(phase)]).astype("float32")
Y = z["y"][:, 1:].astype("float32")


def train_score(pred, r):
    active = z["a"][r, 1:] > 0.02
    e = (pred - Y[r]) ** 2
    return 100 * np.mean(
        [np.sqrt(e[active & (z["s"][r, None] == j)].mean()) for j in sites]
    )


def neural(name, seed=42, steps=96, check=False, reuse=False):
    import torch
    from torch import nn

    torch.set_num_threads(2)
    seq, ends = data_seq(z)
    seq = torch.tensor(seq).unfold(0, 96, 1).transpose(1, 2)
    tab = torch.tensor(
        np.column_stack(
            [StandardScaler().fit(raw[tr]).transform(raw).clip(-8, 8), X[:, 70:]]
        )
    )
    targets = torch.tensor(Y)

    class ForecastNet(nn.Module):
        def __init__(self, d, drop):
            super().__init__()
            self.proj = nn.Linear(144, d)
            if name == "Transformer":
                self.encoder = nn.TransformerEncoder(
                    nn.TransformerEncoderLayer(
                        d, heads, 2 * d, drop, "gelu", batch_first=True
                    ),
                    layers,
                )
                pos = torch.arange(12)[:, None] * torch.exp(
                    -np.log(10000) * torch.arange(0, d, 2) / d
                )
                self.register_buffer(
                    "pos", torch.stack([pos.sin(), pos.cos()], -1).reshape(12, d)
                )
            else:
                self.encoder = getattr(nn, name)(d, d, num_layers=layers, batch_first=True)
            self.head = nn.Sequential(
                nn.Linear(102 + d, 128),
                nn.ReLU(),
                nn.Dropout(drop),
                nn.Linear(128, 64),
                nn.ReLU(),
                nn.Linear(64, 16),
            )

        def forward(self, r):
            # All 96 historical samples are preserved in 12 chronological patches.
            h = self.proj(seq[ends[r] - 95].reshape(len(r), 12, 144)[:, -steps // 8 :])
            h = (
                self.encoder(h + self.pos[-h.shape[1] :])
                if name == "Transformer"
                else self.encoder(h)[0]
            )
            return self.head(torch.cat([h[:, -1], tab[r]], 1))

    # Three full-data configurations plus one selected by a fixed-budget random screen.
    base = [(32,.001,.1,512,1,4,.0001), (64,.0003,.2,512,1,4,.0001),
            (32,.003,0.,256,1,4,.0001)]
    import itertools
    grid = list(itertools.product(
        [16,32,48,64,96], [.0001,.0003,.0006,.001,.002,.003],
        [0.,.1,.2,.3,.4], [256,512,1024], [1,2],
        ([2,4,8] if name=="Transformer" else [4]), [0.,1e-5,1e-4,1e-3]))
    grid = [v for v in grid if v not in base]
    random = np.random.default_rng(2026)
    pool = [grid[j] for j in random.choice(len(grid),21,replace=False)]
    small = np.sort(random.choice(tr,12288,replace=False))
    dev = np.sort(random.choice(idx[va],6144,replace=False))
    screen = []
    log = []
    if reuse:
        log = pd.read_csv(res/(name+'.csv')).query('trial < 3').to_dict('records')
        for row in log:
            row.update(layers=1,heads=4 if name=="Transformer" else 0,decay=.0001)
    for trial in ([1] if check else list(range(4))):
        if trial < 3 and reuse:
            continue
        if trial == 3:
            for num, params in enumerate(pool):
                d, lr, drop, bs, layers, heads, wd = params
                torch.manual_seed(seed)
                rng = np.random.default_rng(seed)
                net = ForecastNet(d,drop)
                opt = torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=wd)
                for epoch in range(2):
                    net.train()
                    for r in np.array_split(rng.permutation(small),len(small)//bs):
                        opt.zero_grad()
                        loss=(net(r)-targets[r]).square().mean()
                        loss.backward()
                        nn.utils.clip_grad_norm_(net.parameters(),1)
                        opt.step()
                net.eval()
                with torch.no_grad():
                    pred=torch.cat([net(r) for r in np.array_split(dev,12)]).numpy()
                val = train_score(pred,dev)
                screen.append(dict(model=name,candidate=num,dim=d,lr=lr,drop=drop,
                                   batch=bs, layers=layers, heads=heads if name=="Transformer" else 0, decay=wd,
                                   val=val))
                pd.DataFrame(screen).to_csv(res/(name+"_screen.csv"),index=False)
                print("screen", num, val, flush=True)
            best_row = min(screen,key=lambda x:x["val"])
            base.append(pool[best_row["candidate"]])
        d,lr,drop,bs,layers,heads,wd=base[trial]
        tag = (("" if name=="GRU" else name)+f"check_{steps}_{seed}") if check else name
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        net = ForecastNet(d, drop)
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)

        @torch.no_grad()
        def predict(rows):
            net.eval()
            return torch.cat(
                [net(r) for r in np.array_split(rows, 1 + len(rows) // 1024)]
            ).numpy()

        best = np.inf
        start = time.monotonic()
        for epoch in range(1, (8 if name == "Transformer" else 6) if check else 11):
            net.train()
            order = rng.permutation(tr)
            for r in np.array_split(order, int(np.ceil(len(tr) / bs))):
                opt.zero_grad()
                loss = (net(r) - targets[r]).square().mean()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1)
                opt.step()
            score = train_score(predict(idx[va]), idx[va])
            subset = tr[::10]
            fit = train_score(predict(subset), subset)
            log.append(
                dict(
                    model=name,
                    trial=trial,
                    dim=d,
                    lr=lr,
                    drop=drop,
                    batch=bs, layers=layers, heads=heads if name=="Transformer" else 0, decay=wd,
                    epoch=epoch,
                    train=fit,
                    val=score,
                    seconds=time.monotonic() - start,
                )
            )
            print(log[-1], flush=True)
            pd.DataFrame(log).to_csv(res / (tag + ".csv"), index=False)
            if score < best:
                best = score
                chosen = epoch
                torch.save(net.state_dict(), out / f"{tag}{trial}.pt")
            if epoch - chosen >= 3:
                break
        net.load_state_dict(torch.load(out / f"{tag}{trial}.pt", weights_only=True))
        np.save(out / f"{tag}{trial}", predict(idx))
        if check:
            return
        pick = min(log, key=lambda r: r["val"])["trial"]
        np.save(out / name, np.load(out / f"{name}{pick}.npy"))


if __name__ == "__main__":
    neural(sys.argv[1], reuse="--reuse" in sys.argv)

