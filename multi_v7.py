"""Map OCR evidence back to separate occlusions in original page coordinates."""
import re
import numpy as np
import cv2 as cv

def split_regions(m):
    H,W=m.shape
    _,labels,stats,centers=cv.connectedComponentsWithStats(np.uint8(m>0))
    threshold=max(20,H*W*.00035,stats[1:,4].max(initial=0)*.012)
    groups=[]
    for j,(x,y,w,h,s) in enumerate(stats[1:],1):
        if s<threshold:continue
        cx,cy=centers[j]
        row='上' if cy/H<.33 else '下' if cy/H>.68 else '中'
        col='左' if cx/W<.34 else '右' if cx/W>.66 else '中'
        label={'中中':'中部','下中':'底部中间','中右':'右侧','中左':'左侧','上中':'顶部中间'}.get(row+col,col+row+'方')
        groups.append(dict(id=len(groups)+1,component=j,position=label,box=[int(x),int(y),int(w),int(h)],point=[round(cx),round(cy)]))
    return labels,groups

def owner(labels,groups,t,g):
    if not groups:return 0
    inv=cv.invertAffineTransform(t)
    H,W=labels.shape
    x,y=np.meshgrid(np.linspace(g['x'],g['end'],21),g['y']+g['pitch']*np.linspace(-.3,.3,5))
    a,b=np.rint(inv@np.array([x.ravel(),y.ravel(),np.ones(x.size)])).astype(int)
    ids=labels[b.clip(0,H-1),a.clip(0,W-1)]
    return max(groups,key=lambda z:np.sum(ids==z['component']))['id']

def preserve_ink(im,visual,m,groups,rows):
    # Restore visible dark strokes near an overextended finger boundary only.
    if len(groups)<2:return visual
    lum,cr,cb=cv.split(cv.cvtColor(im,cv.COLOR_BGR2YCrCb))
    red=cv.GaussianBlur(cr.astype('float32')-cb,(0,0),3)
    base=cv.GaussianBlur(lum,(0,0),4)
    near=cv.distanceTransform(np.uint8(m>0),cv.DIST_L2,3)<min(30,min(m.shape)*.024)
    sel=(base.astype(float)-lum>20)&(lum<148)&(base>103)&(red<33)&near
    alpha=cv.GaussianBlur(np.float32(sel),(3,3),.6)
    valid=np.zeros_like(m)
    for r in rows:
        if 'bounds' in r and not r.get('paint'):cv.fillConvexPoly(valid,np.int32(r['bounds']),255)
    alpha[(m==0)|(valid==0)]=0
    return np.uint8(np.rint(visual*(1-alpha[:,:,None])+im*alpha[:,:,None]))

def parallel_hint(left):
    # Partial continuation of a repeated grammatical frame, never printed as original.
    found=re.search(r'是(一[个种件项类部只座条位])([一-鿿]{1,5})[；;，,](?:作为|对于|至于)([一-鿿]{1,5})[，,]是(一[个种件项类部只座条位]?)$',left)
    if not found or not found[1].startswith(found[4]):return ''
    return found[1][len(found[4]):]+found[3]

def mark(overlay,groups):
    if len(groups)<2:return
    radius=max(13,round(min(overlay.shape[:2])*.025))
    for z in groups:
        x,y=z['point'];x=max(radius,min(overlay.shape[1]-radius,x));y=max(radius,min(overlay.shape[0]-radius,y))
        cv.circle(overlay,(x,y),radius,(62,70,18),-1,cv.LINE_AA)
        text=str(z['id']);scale=radius/22
        (ww,hh),_=cv.getTextSize(text,0,scale,2)
        cv.putText(overlay,text,(x-ww//2,y+hh//2),0,scale,(255,255,255),2,cv.LINE_AA)
