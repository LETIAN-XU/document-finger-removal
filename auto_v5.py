"""Local, automatic page-edge removal. Keep replacement provenance separate."""
import cv2 as cv
import numpy as np
from finger import mask

def grow(m,r):
    return cv.dilate(m,cv.getStructuringElement(cv.MORPH_ELLIPSE,(2*r+1,2*r+1)))

def detect(im,nets):
    h,w=im.shape[:2]
    m=mask(im,nets['v3'])
    aux=mask(im,nets['partial'])
    v2=mask(im,nets['v2'])
    # A thick edge-connected component must also have chromatic support.
    _,cr,cb=cv.split(cv.cvtColor(im,cv.COLOR_BGR2YCrCb))
    warm=(cr>135)&(cr.astype('int16')-cb>10)
    kept=np.zeros_like(m)
    for seed,other in [(m,cv.bitwise_or(aux,v2)),(aux,v2)]:
        n,lab,stats,_=cv.connectedComponentsWithStats(seed)
        for i in range(1,n):
            x,y,a,b,s=stats[i]
            if not .00025*h*w<=s<=.135*h*w or min(a,b)<.014*min(h,w):continue
            if min(x/w,y/h,(w-x-a)/w,(h-y-b)/h)>.014 or s<.23*a*b:continue
            part=lab==i
            if (kept[part]>0).mean()>.15:continue
            hit=(other[part]>0).mean()
            if hit<.17 or warm[part].mean()<.27:continue
            # For muted fingertips accept strong agreement of the two independent masks.
            agreed=seed is m and (v2[part]>0).mean()>=.85 and warm[part].mean()>=.5
            if np.percentile(cr[part],75)<143 and (aux[part]>0).mean()<.35 and not agreed:continue
            if seed is aux and hit<.42:continue
            # Use a local chroma contrast test to reject uniformly tinted paper.
            r=max(2,round(.08*min(a,b)))
            edge=grow(part.astype('uint8'),r*2).astype(bool)&~part
            if not edge.any() or np.median(cr[part])<np.median(cr[edge])+4:continue
            core=part.astype('uint8')*255
            halo=(grow(core,r)>0)&(v2>0)&warm
            if agreed:
                # Include the fingertip predicted by V2, even at its less saturated edge.
                _,components=cv.connectedComponents(v2)
                ids,counts=np.unique(components[part & (v2>0)],return_counts=True)
                for key,count in zip(ids,counts):
                    if count>=.18*s and (components==key).sum()<1.6*s:
                        halo|=(components==key)&(grow(core,3*r)>0)
            core[halo]=255
            # Limit soft borders with paper-relative redness. Avoid swallowing nearby glyphs.
            red=cv.GaussianBlur(cr,(5,5),1).astype(float)
            threshold=np.median(cr[edge])+max(3.,.19*(np.median(cr[part])-np.median(cr[edge])))
            if np.median(cr[part])-np.median(cr[edge])>9:
                narrow=grow(core,max(2,r//2))
                inner=cv.erode(core,cv.getStructuringElement(cv.MORPH_ELLIPSE,(2*r+1,2*r+1)))
                support=(red>=threshold)&(narrow>0)
                core=cv.morphologyEx(np.uint8(support|(inner>0))*255,cv.MORPH_CLOSE,np.ones((5,5),np.uint8))
                _,labels=cv.connectedComponents(core)
                core=np.uint8(np.isin(labels,np.unique(labels[part & (core>0)])))*255
            contours=cv.findContours(core,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0]
            cv.drawContours(kept,contours,-1,255,-1)
    return kept

def paper(im,m):
    if not m.any():return im.copy(),m.copy()
    h,w=m.shape
    region=np.zeros_like(m)
    lum,red,_=cv.split(cv.cvtColor(im,cv.COLOR_BGR2YCrCb))
    neutral=np.median(red)<=130
    n,lab,stats,_=cv.connectedComponentsWithStats(m)
    for i,(x,y,a,b,s) in enumerate(stats[1:],1):
        r=max(2,round(min(a,b)*.028))
        if neutral:r=max(r,min(6,round(.1*min(a,b))))
        region|=grow(np.uint8(lab==i)*255,r)
    # Protect dark, neutral, fine strokes close to the mask boundary.
    high=cv.subtract(cv.morphologyEx(lum,cv.MORPH_CLOSE,np.ones((9,9),np.uint8)),lum)
    rim=cv.distanceTransform(region,cv.DIST_L2,3)<max(4,min(h,w)*.027)
    if neutral:
        # Printed strokes on a neutral page have little chromatic variation.
        spread=im.max(axis=2)-im.min(axis=2)
        protected=(high>10)&(spread<12)&rim&(lum<140)
    else:
        strokes=(high>13)&(red<139)&rim
        _,idx,stats,_=cv.connectedComponentsWithStats(np.uint8(strokes))
        retain=(stats[:,4]>max(9,.000014*h*w))&(stats[:,2]>=3)
        retain[0]=False
        protected=grow(np.uint8(retain[idx]),1)>0
    region[protected]=0
    # Sample the local paper behind small dark strokes. Diffuse only low frequencies.
    scale=min(1.,680/max(h,w));size=(round(w*scale),round(h*scale))
    small=cv.resize(im,size,interpolation=cv.INTER_AREA)
    cut=cv.resize(region,size,interpolation=cv.INTER_AREA)>0
    bg=cv.morphologyEx(small,cv.MORPH_CLOSE,cv.getStructuringElement(cv.MORPH_ELLIPSE,(9,9)))
    bg=cv.GaussianBlur(bg,(0,0),1.8).astype('float32')
    unknown=grow(np.uint8(cut),1)>0
    valid=np.float32(~unknown)
    stack=[]
    z=bg*valid[:,:,None]
    while min(valid.shape)>4 and valid.min()<.05:
        stack.append((z,valid));z=cv.pyrDown(z);valid=cv.pyrDown(valid)
    fill=z/np.maximum(.001,valid[:,:,None])
    for z,valid in reversed(stack):
        fill=cv.resize(fill,valid.shape[::-1],interpolation=cv.INTER_CUBIC)
        for _ in range(5):fill=z+(1-valid[:,:,None])*cv.GaussianBlur(fill,(5,5),1.4)
    texture=cv.resize(fill,(w,h),interpolation=cv.INTER_CUBIC)
    alpha=np.minimum(1,cv.distanceTransform(region,cv.DIST_L2,3)/max(1,min(h,w)*.004))
    alpha[(m>0)&(region>0)]=1
    rng=np.random.default_rng(17)
    texture+=rng.normal(0,.68,(h,w,1)).astype('float32')
    out=im.copy();sel=region>0
    out[sel]=np.clip(np.rint(im[sel]+alpha[sel,None]*(texture[sel]-im[sel])),0,255).astype('uint8')
    return out,region
