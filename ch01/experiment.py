"""Reproduce the lecture tables on CPU. No external downloads."""
import os
from pathlib import Path
os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
import torch
from torch import nn
import numpy as np
from PIL import Image

DATA = Path(__file__).resolve().parents[1] / "data"
OUT = DATA / "review"
OUT.mkdir(exist_ok=True)
torch.set_num_threads(4)
torch.use_deterministic_algorithms(True)
root = DATA / "MNIST" / "raw"
x = np.fromfile(root / "train-images-idx3-ubyte", "u1", offset=16).reshape(-1, 1, 28, 28)
y = np.fromfile(root / "train-labels-idx1-ubyte", "u1", offset=8)
images = torch.tensor(x[:14000], dtype=torch.float32) / 255
targets = torch.tensor(y[:14000], dtype=torch.long)
ds = images[12000:]
truth = targets[12000:]
right = torch.zeros_like(ds)
right[:, :, :, 4:] = ds[:, :, :, :-4]
valid = ds[:, :, :, -4:].flatten(1).amax(1) == 0
print("torch", torch.__version__, "kept", valid.sum().item())
pred = []
for key in ("linear", "mlp", "cnn"):
    torch.manual_seed(17)
    if key == "linear":
        net = nn.Sequential(nn.Flatten(), nn.Linear(784, 10))
    elif key == "mlp":
        net = nn.Sequential(nn.Flatten(), nn.Linear(784, 64), nn.ReLU(), nn.Linear(64, 10))
    else:
        net = nn.Sequential(nn.Conv2d(1,8,3,padding=1), nn.ReLU(), nn.MaxPool2d(2),
                            nn.Conv2d(8,16,3,padding=1), nn.ReLU(), nn.MaxPool2d(2),
                            nn.Flatten(), nn.Linear(784,10))
    opt = torch.optim.Adam(net.parameters(), lr=.001)
    rng = torch.Generator().manual_seed(17)
    loss = nn.CrossEntropyLoss()
    for epoch in range(3):
        for ix in torch.randperm(12000, generator=rng).split(64):
            opt.zero_grad()
            loss(net(images[ix]), targets[ix]).backward()
            opt.step()
    net.eval()
    with torch.no_grad():
        original, moved = (torch.cat([net(batch) for batch in a.split(64)]).argmax(1)
                           for a in (ds,right))
        pred.append(original)
        if key == "mlp":
            # Trace a real hidden unit on validation sample 12017 (label 3).
            sample = ds[17:18]
            a = net[:2](sample)[0]
            h = a.relu()
            z = net[3](h)
            diff = net[3].weight[3] - net[3].weight[2]
            j = int((h * diff).argmax())
            muted = h.clone()
            muted[j] = 0
            q = net[3](muted)
            print("unit, input, difference in weights, contribution, original/ablated margin",
                  j, float(a[j]), float(diff[j]), float(h[j] * diff[j]),
                  float(z[3] - z[2]), float(q[3] - q[2]))
            print("active, inactive, predictions", int((a>0).sum()), int((a<=0).sum()),
                  int(z.argmax()), int(q.argmax()))
            assert torch.allclose((z[3]-z[2]) - (q[3]-q[2]), h[j]*diff[j], atol=1e-5)
        print(key, "parameters", sum(p.numel() for p in net.parameters()),
              "correct", (original==truth).sum().item(),
              "before and after", *[int(((p==truth)&valid).sum()) for p in (original,moved)],
              "changed", int(((original!=moved)&valid).sum()))
for pattern in ((1,1,1),(0,1,1),(0,0,1),(1,1,0),(0,0,0)):
    candidates = [i for i in range(len(truth)) if tuple(int(p[i]==truth[i]) for p in pred)==pattern]
    if candidates:
        i=candidates[0]
        print("index truth linear mlp cnn", i+12000, int(truth[i]), *[int(p[i]) for p in pred])
        Image.fromarray(x[i+12000,0]).save(OUT / f"sample-{i+12000}.png")
