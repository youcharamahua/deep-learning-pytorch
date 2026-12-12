"""Reproduce the two-feature demonstration and check the activation examples."""
from pathlib import Path
import numpy as np
from PIL import Image

data = Path(__file__).resolve().parents[1] / "data"
out = data / "review"
out.mkdir(exist_ok=True)
root = data / "MNIST" / "raw"
images = np.fromfile(root / "t10k-images-idx3-ubyte", "u1", offset=16).reshape(-1,28,28)
labels = np.fromfile(root / "t10k-labels-idx1-ubyte", "u1", offset=8)
keep = ~images[:, :, -4:].any(axis=(1,2))
values = images[:,10:18,:][:,:,[10,14,18]].sum(axis=1)
features = np.column_stack((values[:,1]/2040, values[:,[0,2]].sum(1)/4080))
X = np.column_stack((features, np.ones(len(images))))
theta = np.array([1., 0., -.5])
A, B = 14, 7862
for i in [A,B]:
    print(i, labels[i], values[i], X[i])
    Image.fromarray(images[i]).save(out / f"digit{i}.png")
assert keep[[A,B]].all() and tuple(labels[[A,B]]) == (1,8)
assert np.allclose(features[[A,B]], [[1,0],[1,3506/4080]])
for eta in [0.,.1,.2,.3]:
    new = theta - eta*X[B]
    scores = X @ new
    accepted = keep & (scores>=0)
    tp, fp = (accepted & (labels==1)).sum(), (accepted & (labels!=1)).sum()
    print("eta, weights+bias, scores A/B, TP, FP", eta, new, scores[[A,B]], tp, fp)
    if eta == .2:
        assert (tp,fp) == (699,45)
        assert np.allclose(scores[[A,B]], [.1, -.04768401576316794])
        assert np.allclose(scores-X@theta, -eta*(X @ X[B]))
print("learning-rate interval", .5/(X[B]@X[B]), .5/(X[A]@X[B]))
t = np.arange(3)
assert np.array_equal(np.maximum(t,0)-2*np.maximum(t-1,0), [0,1,0])
for v in [-6.,0.,6.]:
    p = 1/(1+np.exp(-v))
    print("input, sigmoid, slope", v,p,p*(1-p))
