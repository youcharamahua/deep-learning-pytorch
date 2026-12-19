"""Read-only ResNet-18 demo on local class photos. The script never downloads weights."""
import os
from pathlib import Path
os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
import torch
from torchvision import models, transforms as T
from PIL import Image

torch.set_num_threads(4)
DATA = Path(__file__).resolve().parents[1] / "data"
out = DATA / "review"
out.mkdir(exist_ok=True)
weights = models.ResNet18_Weights.IMAGENET1K_V1
filename = weights.url.rsplit("/", 1)[1]
cache = Path(torch.hub.get_dir()) / "checkpoints" / filename
path = DATA / "weights" / filename
if not path.exists():
    path = cache
model = models.resnet18(weights=None)
model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
model.eval()
pets = DATA / "oxford-pets/images"
sources = (DATA/"examples/cat.jpg", pets/"Abyssinian_100.jpg", pets/"american_bulldog_100.jpg")
preprocess = weights.transforms()
x = torch.stack([preprocess(Image.open(p).convert("RGB")) for p in sources])

@torch.inference_mode()
def trace():
    first = model.relu(model.bn1(model.conv1(x)))
    block1 = model.layer1(model.maxpool(first))
    block2 = model.layer2(block1)
    block3 = model.layer3(block2)
    last = model.layer4(block3)
    logits = model.fc(last.mean((2,3)))
    torch.testing.assert_close(logits, model(x))
    # Identical 64-by-64 occlusions filled with the channel means (zero after normalization).
    trials = x[:1].repeat(4,1,1,1)
    for j,(left,top) in enumerate([(84,24),(160,24),(0,144)],start=1):
        trials[j,:,top:top+64,left:left+64]=0
    scores = model(trials)
    torch.testing.assert_close(scores[0],logits[0],atol=1e-4,rtol=1e-4)
    for i,sample in enumerate(trials[1:],1):
        raw = sample*torch.tensor(preprocess.std)[:,None,None]+torch.tensor(preprocess.mean)[:,None,None]
        T.ToPILImage()((raw*255).round().clamp(0,255).byte()).save(out/f"mask-{i}.png")
    print("top",[(weights.meta['categories'][k],float(scores[0,k])) for k in scores[0].topk(8).indices])
    print("scores, labels", scores[:,[904,281,282,285]], [weights.meta['categories'][j] for j in scores.argmax(1)])
    for j in (904,281,282,285):
        local = torch.einsum('c,chw->hw',model.fc.weight[j],last[0])
        print(j,float(local.min()),float(local.max()),float(local.mean()),float(model.fc.bias[j]))
        torch.testing.assert_close(local.mean()+model.fc.bias[j],logits[0,j])
        export(local.clamp(min=0)/34,f"compare-{j}")
    for i, src in enumerate(sources):
        label = int(logits[i].argmax())
        cam = torch.einsum("c,chw->hw", model.fc.weight[label],last[i])
        bias = model.fc.bias[label]
        torch.testing.assert_close(cam.mean()+bias,logits[i,label])
        print(src.name, label, weights.meta["categories"][label], "mean bias logit",
              float(cam.mean()),float(bias),float(logits[i,label]),"min max",float(cam.min()),float(cam.max()))

        pixels = x[i]*torch.tensor(preprocess.std)[:,None,None]+torch.tensor(preprocess.mean)[:,None,None]
        T.ToPILImage()((pixels*255).round().clamp(0,255).byte()).save(out/f"rgb-{i}.png")
        for j, layer in enumerate([first,block1,block2,block3,last]):
            rms = layer[i].square().mean(0).sqrt()
            export(rms/rms.max(),f"rgb-{i}-layer{j}")
        export(cam.clamp(min=0)/cam.max(),f"rgb-{i}-cam")

def export(values, key):
    pixels = (values.clamp(0,1)*255).round().byte().numpy()
    Image.fromarray(pixels).resize((448,448),Image.Resampling.NEAREST).save(out/(key+".png"))

if __name__ == "__main__":
    trace()
