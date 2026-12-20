"""Optional scan rendering, preserving the original removal and estimate layers."""
import cv2 as cv
import numpy as np
from scan import candidates

def page_quad(a):
    h,w=a.shape[:2]
    for score,q in candidates(a):
        if score<.60:break
        if cv.contourArea(q)<.46*h*w:continue
        if np.any(q<.012*min(w,h)) or np.any(q>np.array([w,h])-.012*min(w,h)):continue
        v=np.roll(q,-1,axis=0)-q
        length=np.linalg.norm(v,axis=1)
        u=v/length[:,None]
        if np.max(np.abs(np.sum(u*np.roll(u,1,axis=0),axis=1)))>.42:continue
        if np.max(length/np.roll(length,2))>1.45:continue
        return q
    return None

def dewarp(a,q):
    size=np.linalg.norm(q-np.roll(q,-1,axis=0),axis=1)
    w,h=[int(round(v)) for v in (size[:2]+size[2:])/2]
    dst=np.float32([[0,0],[w-1,0],[w-1,h-1],[0,h-1]])
    return cv.warpPerspective(a,cv.getPerspectiveTransform(q,dst),(w,h),flags=cv.INTER_CUBIC)

def angle_of_text(a):
    h,w=a.shape[:2];s=min(1,780/max(h,w))
    gray=cv.resize(cv.cvtColor(a,cv.COLOR_BGR2GRAY),None,fx=s,fy=s,interpolation=cv.INTER_AREA)
    h,w=gray.shape
    ink=cv.subtract(cv.GaussianBlur(gray,(0,0),3),gray)
    y,x=np.where(ink>19)
    sel=(x>.07*w)&(x<.93*w)&(y>.06*h)&(y<.94*h)
    x=x[sel];y=y[sel]
    if x.size<500:return 0.
    step=max(1,len(y)//30000);x=x[::step];y=y[::step]
    def score(theta):
        t=np.deg2rad(theta)
        row=np.rint(y*np.cos(t)-x*np.sin(t)).astype('int32')
        density=np.bincount(row-row.min()).astype('float32')
        density=np.convolve(density,[.25,.5,.25])
        return float(density@density)
    coarse=np.arange(-28,29);values=[score(t) for t in coarse]
    best=coarse[np.argmax(values)]
    if abs(best)>=28:return 0.
    theta=max(np.arange(best-1,best+1.01,.1),key=score)
    if abs(theta)<.45 or score(theta)<1.1*np.median(values) or score(theta)<1.035*score(0):return 0.
    return round(float(theta),1)

def flatten_light(a):
    h,w=a.shape[:2];s=min(1,820/max(h,w));size=(max(1,round(w*s)),max(1,round(h*s)))
    small=cv.resize(a,size,interpolation=cv.INTER_AREA)
    k=max(9,round(min(size)*.037))|1
    bright=cv.morphologyEx(small,cv.MORPH_CLOSE,cv.getStructuringElement(cv.MORPH_ELLIPSE,(k,k)))
    bright=cv.GaussianBlur(bright,(0,0),max(3,k*.47))
    bg=cv.resize(bright,(w,h),interpolation=cv.INTER_LINEAR).astype('float32')
    # Limit the gain on dark borders. Subtract a mild local unsharp mask for faint strokes.
    x=a.astype('float32')/np.maximum(bg,85)
    x=np.clip((x-.975)*1.48+.975,0,1)*254
    x+=.45*(x-cv.GaussianBlur(x,(0,0),1.1))
    return np.uint8(np.clip(x,0,255))

def scan_document(a,q=None):
    angle=angle_of_text(a)
    z=flatten_light(a)
    if angle:
        h,w=z.shape[:2]
        T=cv.getRotationMatrix2D((w/2,h/2),angle,1.)
        W,H=np.ceil(np.abs(T[:,:2])@[w,h]).astype(int)
        T[:,2]+=[(W-w)/2,(H-h)/2]
        z=cv.warpAffine(z,T,(int(W),int(H)),flags=cv.INTER_CUBIC,borderValue=(250,250,250))
    return z,('四角透视校正' if q is not None else '保留完整画幅')+('，文字行旋转 %.1f°'%angle if angle else '')+'，均衡光照并增强笔画'
