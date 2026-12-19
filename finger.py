"""Finger segmentation and conservative same-page recovery for rectified images."""
import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from networks import ROOT
from scan import align, defects
from guard_v2 import guard

SIZE=(128,180)
def block(c,k):
    return nn.Sequential(nn.Conv2d(c,k,3,padding=1,bias=False),nn.BatchNorm2d(k),nn.ReLU(),
                         nn.Conv2d(k,k,3,padding=1,bias=False),nn.BatchNorm2d(k),nn.ReLU())

class FingerNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.e1=block(3,8)
        self.e2=block(8,16)
        self.mid=block(16,32)
        self.d2=block(48,16)
        self.d1=block(24,8)
        self.out=nn.Conv2d(8,1,1)
    def forward(self,x):
        a=self.e1(x)
        b=self.e2(F.max_pool2d(a,2))
        c=self.mid(F.max_pool2d(b,2))
        u=self.d2(torch.cat([b,F.interpolate(c,scale_factor=2,mode='bilinear',align_corners=False)],1))
        return self.out(self.d1(torch.cat([a,F.interpolate(u,scale_factor=2,mode='bilinear',align_corners=False)],1)))

def tensor(page):
    rgb=cv2.resize(page,SIZE,interpolation=cv2.INTER_AREA)[:,:,::-1].copy()
    return torch.from_numpy(rgb).permute(2,0,1).float()/255

def load(version="v1"):
    net=FingerNet()
    net.load_state_dict(torch.load(ROOT/'models'/dict(v1='finger.pt',v2='finger_v2.pt',template='finger_template.pt')[version],map_location='cpu',weights_only=True))
    return net.eval()

@torch.inference_mode()
def mask(page,net):
    if net is None:return defects(page)[0]
    if hasattr(net,'predict'):return net.predict(page)
    pred=torch.sigmoid(net(tensor(page)[None]))[0,0].numpy()
    return np.uint8(cv2.resize(pred,page.shape[1::-1])>=0.5)*255

def recover(page,net,reference=None,check=False):
    pred=mask(page,net)
    # A small buffer reduces seams from fractional pixels at the finger boundary.
    region=cv2.dilate(pred,np.ones((5,5),np.uint8))
    repair=cv2.inpaint(page,region,3,cv2.INPAINT_TELEA)
    hh,ww=pred.shape
    ink=(cv2.cvtColor(page,cv2.COLOR_BGR2GRAY)<145)&(region==0)
    cols=np.where(ink.mean(0)>.008)[0]
    margin=np.zeros_like(pred,bool)
    if len(cols)>2:
        margin[:,:max(0,min(int(.10*ww),cols[0]-3))]=True
        margin[:,min(ww,max(int(.90*ww),cols[-1]+4)):]=True
    restored=page.copy()
    fill=margin&(region>0)
    restored[fill]=repair[fill]
    used=np.zeros_like(pred,bool)
    aligned=align(reference,page) if reference is not None else None
    if aligned is not None:
        other,valid=aligned
        bad=cv2.dilate(mask(other,net),np.ones((7,7),np.uint8))
        if not check or guard(page,other,valid,region,bad):
            glare=defects(other)[1]
            used=(region>0)&(bad==0)&(valid==255)&(glare==0)&(other.min(2)<248)
            restored[used]=other[used]
    missing=(region>0)&~used&~fill
    overlay=page.copy()
    for area,color in [(region>0,(35,126,245)),(used,(135,162,10))]:
        overlay[area]=np.uint8(.38*page[area]+.62*np.array(color))
    return dict(mask=pred,overlay=overlay,preview=repair,scan=restored,used=np.uint8(used)*255,
                unresolved=np.uint8(missing)*255,margin=np.uint8(fill&~used)*255)
