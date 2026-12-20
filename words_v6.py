"""Find repeated English words by aligning surviving strokes. No answer key or reference page."""
import cv2 as cv,numpy as np,subprocess,shutil,re
from collections import defaultdict
from dataclasses import dataclass

@dataclass
class Word:
    t:str
    x:int
    y:int
    w:int
    h:int
    conf:float

def ocr(im):
    exe=shutil.which('tesseract')
    if not exe:return []
    scale=min(3,2300/max(im.shape[:2]))
    a=cv.resize(im,None,fx=scale,fy=scale,interpolation=cv.INTER_CUBIC)
    r=subprocess.run([exe,'stdin','stdout','-l','eng','--psm','6','tsv'],input=cv.imencode('.png',a)[1].tobytes(),capture_output=True,timeout=18)
    lines=defaultdict(list)
    for line in r.stdout.decode().splitlines()[1:]:
        f=line.split('\t')
        if len(f)!=12 or f[0]!='5' or not f[-1].strip():continue
        lines[tuple(f[1:5])].append(Word(f[-1],*[round(int(v)/scale) for v in f[6:10]],float(f[10])))
    return [g for g in lines.values() if len(g)>=2]

def recover_words(im,area):
    if not area.any():return im,[]
    lines=ocr(im)
    valid=lambda a:a.conf>=83 and re.fullmatch('[a-zA-Z]{3,18}',a.t)
    if sum(bool(valid(a)) for row in lines for a in row)<5:return im,[]
    y=cv.cvtColor(im,cv.COLOR_BGR2GRAY)
    ink=cv.subtract(cv.morphologyEx(y,cv.MORPH_CLOSE,np.ones((13,13),np.uint8)),y).astype(np.float32)
    ink[ink<13]=0
    h,w=y.shape
    out=im.copy();info=[]
    pool=[]
    for row in lines:
        for j,a in enumerate(row):
            x0,y0=a.x-1,a.y-1;x1,y1=a.x+a.w+1,a.y+a.h+1
            if not valid(a) or x0<0 or y0<0 or x1>w or y1>h or area[y0:y1,x0:x1].any():continue
            tile=ink[y0:y1,x0:x1]
            if tile.max()<40:continue
            pool.append((a,j==0,j==len(row)-1,tile))
    for row in lines:
        # Preserve high confidence context. Group broken OCR fragments in the same gap.
        flags=[]
        for a in row:
            pad=max(2,round(a.h*.23))
            touch=area[max(0,a.y-pad):a.y+a.h+pad,max(0,a.x-pad):a.x+a.w+pad]
            flags.append(touch.size>0 and (touch>0).mean()>.18)
        for j in range(len(row)):
            if not flags[j] or (j and flags[j-1]):continue
            end=j
            while end+1<len(row) and flags[end+1]:end+=1
            if j==0 and end+1==len(row):continue
            peers=[v for z,v in enumerate(row) if not flags[z] and v.conf>65 and len(v.t)>1]
            if not peers:continue
            H=int(np.median([v.h for v in peers]))
            base=int(np.median([v.y+v.h for v in peers]))
            if H<7:continue
            left=row[j-1] if j else None;right=row[end+1] if end+1<len(row) else None
            start=min(v.x for v in row[j:end+1]);stop=max(v.x+v.w for v in row[j:end+1])
            alts={}
            for a,first,last,tile in pool:
                if a.h<.6*H or a.h>1.65*H:continue
                if left is None and not first:continue
                if right is None and not last:continue
                if abs(a.w-(stop-start))>1.35*H:continue
                xx=left.x+left.w+round(.45*H) if left else a.x
                if abs(xx-start)>H:continue
                if right and abs(right.x-xx-a.w-.45*H)>.65*H:continue
                th,tw=tile.shape
                # x/y offset search allows for rounding and descenders.
                for dy in range(-max(3,H//4),max(4,H//3+1)):
                    top=base-H+dy-1
                    if top<0 or top+th>h:continue
                    for dx in range(-3,4):
                        x=xx+dx-1
                        if x<0 or x+tw>w:continue
                        sl=np.s_[top:top+th,x:x+tw];known=area[sl]==0
                        target=ink[sl]*known;ref=tile*known
                        if np.sum(ref>35)<15 or np.sum(target>35)<14:continue
                        total=float((tile*tile).sum());fraction=float((ref*ref).sum())/max(total,1)
                        if not .105<fraction<.96:continue
                        score=float((target*ref).sum()/np.sqrt(max(1,(target*target).sum()*(ref*ref).sum())))
                        if a.t not in alts or score>alts[a.t][0]:alts[a.t]=(score,sl,tile)
            if not alts:continue
            best=sorted(alts,key=lambda k:-alts[k][0]);word=best[0]
            score,sl,tile=alts[word]
            if score<.81 or (len(best)>1 and score-alts[best[1]][0]<.065):continue
            alpha=np.clip(tile/max(1,np.percentile(tile,99)),0,1)
            alpha[area[sl]==0]=0
            if (alpha>.25).sum()<6:continue
            a=alpha[:,:,None];blend=out[sl]*(1-a)+np.array([139,88,12])*a
            out[sl]=np.uint8(np.rint(blend))
            info.append(dict(word=word,left=' '.join(z.t for z in row[max(0,j-3):j])+' ',right=' '+' '.join(z.t for z in row[end+1:end+5]),score=round(score,3),paint=True,method='repeat'))
    return out,info
