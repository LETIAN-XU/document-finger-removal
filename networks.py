from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import mobilenet_v3_small

ROOT = Path(__file__).resolve().parent
GEO_SIZE = (160, 112)
SHADOW_SIZE = (144, 96)


def tensor(rgb):
    return torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1))).float().div(255)


def geo_input(bgr):
    rgb = cv2.cvtColor(cv2.resize(bgr, GEO_SIZE, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    return (tensor(rgb) - torch.tensor([.485,.456,.406])[:,None,None]) / torch.tensor([.229,.224,.225])[:,None,None]


class Corners(nn.Module):
    """Frozen low-level features preserve position; the small head sees the whole page."""
    def __init__(self, pretrained=None):
        super().__init__()
        base = mobilenet_v3_small(weights=None)
        if pretrained:
            base.load_state_dict(torch.load(pretrained, map_location='cpu', weights_only=True))
        self.features = base.features[:4].requires_grad_(False)
        self.head = nn.Sequential(nn.Conv2d(24,24,3,padding=1),nn.ReLU(),
                                  nn.AdaptiveAvgPool2d((7,10)),nn.Flatten(),
                                  nn.Linear(24*7*10,96),nn.ReLU(),nn.Linear(96,8),nn.Sigmoid())

    def forward(self,x):
        return self.head(self.features(x)).reshape(-1,4,2)


def shadow_inputs(bgr):
    rgb = cv2.cvtColor(cv2.resize(bgr, SHADOW_SIZE, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    x = tensor(rgb)
    bg = cv2.morphologyEx(rgb,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(9,9)))
    bg = cv2.GaussianBlur(bg,(5,5),1.1).astype(np.float32)
    white = np.percentile(bg,95,axis=(0,1))
    gain = (white / np.maximum(bg,20)).clip(1,2.6).astype('float32')
    gain = torch.from_numpy(np.ascontiguousarray(gain.transpose(2,0,1)))
    return torch.cat([x,gain-1])


def conv(i,o):
    return nn.Sequential(nn.Conv2d(i,o,3,padding=1),nn.ReLU(),nn.Conv2d(o,o,3,padding=1),nn.ReLU())


class ShadeNet(nn.Module):
    """U-shaped network estimates a bounded RGB gain for full-resolution correction."""
    def __init__(self):
        super().__init__()
        self.enc = conv(6,8)
        self.deep = conv(8,16)
        self.dec = conv(24,8)
        self.out = nn.Conv2d(8,3,1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self,x):
        skip=self.enc(x)
        deep=self.deep(F.avg_pool2d(skip,2))
        dec=self.dec(torch.cat([skip,F.interpolate(deep,size=skip.shape[-2:],mode='bilinear',align_corners=False)],1))
        return (1+x[:,3:] + 0.7*torch.tanh(self.out(dec))).clamp(0.85,2.8)


def correct_shade(bgr,model=None,guard=True):
    x=shadow_inputs(bgr).unsqueeze(0)
    with torch.inference_mode():
        gain=(1+x[:,3:] if model is None else model(x))[0].permute(1,2,0).numpy()[:,:,::-1]
    if guard:
        luminance=cv2.cvtColor(cv2.resize(bgr,SHADOW_SIZE,interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2GRAY)
        field=cv2.morphologyEx(luminance,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(9,9)))
        lo,hi=np.percentile(field,[20,80])
        if hi-lo<max(7,.035*hi):
            return bgr.copy()
    gain=cv2.resize(gain,(bgr.shape[1],bgr.shape[0]),interpolation=cv2.INTER_LINEAR)
    return np.uint8(np.clip(bgr.astype(np.float32)*gain,0,255))


def load_models():
    corner,shade=Corners(),ShadeNet()
    choice=(ROOT/'models/shadow_choice.txt').read_text().strip()
    for net,name in [(corner,'corners'),(shade,choice)]:
        net.load_state_dict(torch.load(ROOT/'models'/f'{name}.pt',map_location='cpu',weights_only=True))
        net.eval()
    return corner,shade
