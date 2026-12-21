"""Find visible examples of a proposed word on the same page and align the ink."""
import cv2 as cv
import numpy as np

def localink(gray,pitch):
    k=max(3,round(.34*pitch))|1
    bg=cv.morphologyEx(gray,cv.MORPH_CLOSE,cv.getStructuringElement(cv.MORPH_ELLIPSE,(k,k)))
    return np.clip((bg.astype('float32')-gray)/np.maximum(bg,55),0,1)

def match(gray,observed,ma,g,rows):
    p=g['pitch'];n=g['n'];word=g['word']
    if n<2 or len(word)!=n or p<12:return None
    H,W=ma.shape;cx=(g['x']+g['end'])/2;cy=g['y']
    tx=max(0,round(g['x']-.62*p));ty=max(0,round(cy-1.07*p))
    x2=min(W,round(g['end']+.62*p));y2=min(H,round(cy+1.07*p))
    if tx>=x2 or ty>=y2:return None
    target=localink(observed[ty:y2,tx:x2],p)

    # Uniform skin carries no reliable alignment information.
    if (target>.25).sum()<p*p*.09:return None
    best=None
    from context_v5 import read_lines
    for text,x,y,w,h in rows:
        if word not in text or abs(y+h/2-cy)<p or len(text)<n+1:continue
        q=w/len(text)
        if not .68*p<q<1.35*p or h>q*2.5:continue
        r0=max(0,round(y+h/2-q*.68));r1=min(H,round(y+h/2+q*.68))
        if r1<=r0:continue
        signal=localink(gray[r0:r1],q)
        white=np.flatnonzero((signal>.19).sum(0)<max(2,int(.04*q)))
        bounds=[int(np.median(v)) for v in np.split(white,np.where(np.diff(white)>1)[0]+1) if len(v)]
        for index in range(len(text)-n+1):
            if text[index:index+n]!=word:continue
            # Perspective and punctuation can shift a word inside its OCR box.
            for l in bounds:
                if abs(l-x-q*index)>1.35*q:continue
                for r in bounds:
                    if not .79*q*n<=r-l<=1.21*q*n or np.mean(ma[r0:r1,l:r]>0)>.02:continue
                    src=signal[:,l:r]
                    if np.mean(src>.23)<.035:continue
                    for width in range(round(.89*n*p),round(1.26*n*p),max(2,round(p*.075))):
                        for height in range(round(1.10*p),round(1.8*p),max(2,round(p*.13))):
                            if width>=target.shape[1] or height>=target.shape[0]:continue
                            tile=cv.resize(src,(width,height))
                            sim=cv.matchTemplate(target,tile,cv.TM_CCORR_NORMED)
                            _,value,_,(dx,dy)=cv.minMaxLoc(sim)
                            if abs(dx+tx+width/2-cx)>.46*p or abs(dy+ty+height/2-cy)>.49*p:continue
                            if best is None or value>best[0]:
                                best=(value,tx+dx,ty+dy,tile,l,r,r0,r1)
    if not best:return None
    value,x,y,tile,*src=best
    if value<.76:return None
    l,r,top,bot=src
    zoom=cv.resize(gray[top:bot,l:r],None,fx=3,fy=3)
    crop=cv.copyMakeBorder(zoom,28,28,30,30,cv.BORDER_CONSTANT,value=255)
    if ''.join(t[0].strip() for t in read_lines(crop))!=word:return None
    a=np.zeros_like(ma);h,w=tile.shape
    a[y:y+h,x:x+w]=np.uint8(np.clip((tile-.075)*390,0,255))
    a[ma==0]=0
    if np.sum(a>100)<.025*p*p:return None
    return a,round(value,3),src
