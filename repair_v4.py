"""LaMa is a marked visual preview only. Never copy inferred text into the conservative scan."""
from pathlib import Path
from functools import lru_cache
import os,hashlib,torch,cv2,numpy as np
from networks import ROOT
WEIGHT=Path(os.getenv('LAMA_PATH',ROOT/'models/big-lama.pt'))
SHA='344c77bbcb158f17dd143070d1e789f38a66c04202311ae3a258ef66667a9ea9'
URL='https://github.com/Sanster/models/releases/download/add_big_lama/big-lama.pt'
def check(path):
    with path.open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=SHA:raise ValueError('Unexpected LaMa checksum')
@lru_cache(1)
def model():
    check(WEIGHT)
    return torch.jit.load(str(WEIGHT),map_location='cpu').eval()
@torch.inference_mode()
def preview(im,m):
    if not m.any():return im.copy()
    x,y,w,h=cv2.boundingRect(m);pad=64
    ys=slice(max(0,y-pad),y+h+pad);xs=slice(max(0,x-pad),x+w+pad)
    roi=im[ys,xs];a=m[ys,xs];H,W=a.shape
    scale=min(1,512/max(H,W));size=tuple(max(8,8*round(v*scale/8)) for v in (W,H))
    rgb=cv2.resize(roi,size)[:,:,::-1].copy()
    t=torch.from_numpy(rgb).permute(2,0,1)[None].float()/255
    hole=torch.from_numpy((cv2.resize(a,size,interpolation=cv2.INTER_AREA)>0).astype('float32'))[None,None]
    z=model()(t,hole)[0].permute(1,2,0).clamp(0,1).mul(255).byte().numpy()
    v=cv2.resize(z[:,:,::-1],(W,H));out=im.copy();out[ys,xs][a>0]=v[a>0]
    return out
if __name__=='__main__':
    import urllib.request
    if not WEIGHT.exists():
        tmp=WEIGHT.with_suffix('.part');urllib.request.urlretrieve(URL,tmp);check(tmp);tmp.replace(WEIGHT)
    check(WEIGHT);print(WEIGHT)
