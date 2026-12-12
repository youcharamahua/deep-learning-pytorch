"""Generate unlabelled image panels for the lecture. Captions are typeset in TeX."""
from illustrations import DATA, OUT, Image, np, torch, conv2d
from torch.nn.functional import pad

OUT.mkdir(exist_ok=True)
raw = np.fromfile(DATA / "MNIST/raw/t10k-images-idx3-ubyte","u1",offset=16).reshape(-1,28,28)
for index in [0, 1, 2, 3, 5, 7, 14]:
    Image.fromarray(raw[index]).save(OUT / f"digit{index}.png")
Image.fromarray(np.roll(raw[2],4,axis=1)).save(OUT / "shift.png")
assert not raw[2,:,-4:].any()
photo = Image.open(DATA / "examples/cat.jpg").convert("L")
a = torch.tensor(np.asarray(photo),dtype=torch.float32)[None,None]
kernels = torch.tensor([
    [[-1,2,-1]]*3,
    [[-1,0,1],[-2,0,2],[-1,0,1]],
    [[-1,-2,-1],[0,0,0],[1,2,1]],
    [[0,1,0],[1,-4,1],[0,1,0]],
    [[1,1,1]]*3],dtype=torch.float32)
res = conv2d(pad(a,(1,1,1,1),mode='reflect'),kernels[:,None])[0]
print("Responses at (952,838)",res[:,838,952].tolist())
assert res[0,838,952] == 118
for name,t in zip(("gray","line","gx","gy","lap","avg"),
                  [a[0,0],127.5+res[0]*.85,res[1].abs(),res[2].abs(),res[3].abs()*3,res[4]/9]):
    img = Image.fromarray(t.clamp(0,255).round().byte().numpy())
    img.crop((852,738,1053,939)).save(OUT / (name+"-crop.png"))
    img.resize((600,800),Image.Resampling.LANCZOS).save(OUT / (name+".png"))
