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
    if key == "cnn":
        initial = net[0](ds[12:13]).detach()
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
        if key == "cnn":
            # Use the same held-out digit for the entire sequence of lecture figures.
            sample = ds[12:13]
            first = net[0](sample)
            pooled = net[1:3](first)
            maps = net[3:6](pooled)[0]
            logits = net[-1](maps.flatten())
            theta = net[-1].weight.reshape(10,16,7,7)
            terms = (theta[3]-theta[5])*maps
            by_channel = terms.sum((1,2))
            j = int(by_channel.argmax())
            muted = maps.clone()
            muted[j].zero_()
            new = net[-1](muted.flatten())
            torch.testing.assert_close(logits[3]-logits[5]-new[3]+new[5], by_channel[j])
            torch.testing.assert_close(logits[3]-logits[5], terms.sum()+net[-1].bias[3]-net[-1].bias[5])
            patch = sample[0,0,19:22,14:17]
            value = (patch*net[0].weight[0,0]).sum()+net[0].bias[0]
            torch.testing.assert_close(first[0,0,20,15], value)
            torch.testing.assert_close(pooled[0,0,10,7], first[0,0,20:22,14:16].relu().max())
            print("index 12012, kernel 0, bias, patch, conv, pool",
                  net[0].weight[0,0], float(net[0].bias[0]), patch,
                  first[0,0,20:22,14:16], float(pooled[0,0,10,7]))
            print("3 and 5 before/after muting channel", j, logits[[3,5]], new[[3,5]],
                  "top class", int(logits.argmax()), int(new.argmax()), "contributions",by_channel)
            def plate(name, values, low, high):
                levels = (values.clamp(low,high)-low)/(high-low)
                im = Image.fromarray((255*levels).round().byte().numpy())
                im.resize((336,336),Image.Resampling.NEAREST).save(OUT / ("cnn-"+name+".png"))
            plate("input", sample[0,0], 0,1)
            plate("init", initial[0,0], -1.1,1.1)
            plate("trained", first[0,0], -1.1,1.1)
            plate("relu", first[0,0].relu(), 0,1.1)
            plate("pool", pooled[0,0], 0,1.1)
            for i in range(8):
                plate(f"first-{i}",first[0,i].relu(),0,1.5)
            for i in range(16):
                plate(f"second-{i}",maps[i],0,3.5)
            # Check the centre weight of channel zero by summing all spatial paths.
            with torch.enable_grad():
                feature = net[0](sample)
                L = loss(net[1:](feature),truth[12:13])
                grad_map, grad_filter = torch.autograd.grad(L,(feature,net[0].weight))
                evidence = grad_map[0,0]*sample[0,0]
            torch.testing.assert_close(evidence.sum(),grad_filter[0,0,1,1])
            # Perturb one parameter in the intermediate result without changing the model.
            step = -0.001 * evidence.sum()
            probe = feature.detach().clone()
            probe[0,0] += step * sample[0,0]
            after = loss(net[1:](probe),truth[12:13])
            print("centre gradient positive, negative, total, step, loss before and after",
                  *[float(t) for t in (evidence.relu().sum(),evidence.clamp_max(0).sum(),evidence.sum(),step,L,after)])
            for tag,layer in [("gradient", grad_map[0,0]),("terms",evidence)]:
                print(tag,float(layer.min()),float(layer.max()))
                peak=float(layer.abs().max())
                plate(tag, layer,-peak,peak)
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
