import cv2 as cv, numpy as np, subprocess
def deskew(im,m):
    gray=cv.cvtColor(im,cv.COLOR_BGR2GRAY)
    ink=cv.subtract(cv.GaussianBlur(gray,(0,0),5),gray)
    ink[m>0]=0
    x,y,w,h=cv.boundingRect(m);center=(x+w/2,y+h/2)
    yy,xx=np.where(ink>17)
    keep=(np.abs(xx-center[0])<w*2.6)&(np.abs(yy-center[1])<max(h,w)*1.95)
    xx=xx[keep]-center[0];yy=yy[keep]-center[1]
    if len(xx)<100:return None
    xx=xx[::max(1,len(xx)//30000)];yy=yy[::max(1,len(yy)//30000)]
    def score(a):
        z=yy*np.cos(np.deg2rad(a))-xx*np.sin(np.deg2rad(a))
        hist=np.bincount(((z-z.min())/3).astype('int32'))
        return np.sum(hist**2)
    angle=max(np.arange(-35,35.1,.5),key=score)
    R=cv.getRotationMatrix2D(center,angle,1)
    R[:,2]+=np.array([im.shape[1]/2,im.shape[0]/2])-center
    def warp(z):return cv.warpAffine(z,R,gray.shape[::-1])
    return warp(ink),warp(m),warp(gray),R
from pathlib import Path
import json, re, os, shutil, functools
from PIL import Image,ImageDraw,ImageFont
import torch
ROOT=Path(__file__).resolve().parent
ASSETS=ROOT/'models'/'zh_bert'
READER=ROOT/'models'/'readpage'
def read_lines(im):
    b=cv.imencode('.png',im)[1].tobytes()
    h,w=im.shape
    if READER.is_file():
        try:
            r=subprocess.run([str(READER)],input=b,capture_output=True,timeout=10,check=True)
            return [(a['text'],*[round(v*s) for v,s in zip(a['box'],[w,h,w,h])]) for a in json.loads(r.stdout)]
        except (OSError,subprocess.SubprocessError,ValueError):pass
    if not shutil.which('tesseract'):return []
    r=subprocess.run(['tesseract','stdin','stdout','-l','chi_sim','--psm','6','tsv'],input=b,capture_output=True,timeout=12)
    rows=[]
    for row in r.stdout.decode().splitlines()[1:]:
        a=row.split('\t')
        if len(a)!=12 or a[0]!='5' or not a[-1].strip():continue
        x,y,ww,hh=map(int,a[6:10])
        if rows and x>=rows[-1][1] and x-rows[-1][1]-rows[-1][3]<hh*1.5 and abs(y-rows[-1][2])<hh:
            t,u,v,c,d=rows.pop();rows.append((t+a[-1],u,min(v,y),x+ww-u,max(v+d,y+hh)-min(v,y)))
        else:rows.append((a[-1],x,y,ww,hh))
    return rows

def gaps(im,m):
    if not m.any():return None,[]
    data=deskew(im,m)
    if data is None:return None,[]
    ink,ma,g,R=data
    h,w=g.shape
    x,y,b,d=cv.boundingRect(ma)
    top=max(0,round(h/2-1.32*max(b,d)));bot=min(h,round(h/2+.82*max(b,d)))
    bw=255-np.clip(ink.astype(float)*7,0,255).astype('uint8')
    bw[ma>0]=255
    rows=read_lines(g[top:bot])
    alt=read_lines(bw[top:bot])
    if not rows:rows=alt
    candidates=[]
    for left,x1,y1,w1,h1 in rows:
        for right,x2,y2,w2,h2 in rows:
            if x1+w1>=x2 or abs(y1+h1/2-y2-h2/2)>.64*max(h1,h2):continue
            if min(len(re.findall('[一-龥]',s)) for s in (left,right))<2:continue
            ymid=round((y1+h1/2+y2+h2/2)/2)+top
            xa=x1+w1;xb=x2
            pitch=np.median([w1/len(left),w2/len(right)])
            if pitch<10 or not (0<=ymid<h):continue
            band=ma[max(0,ymid-int(pitch*.35)):ymid+int(pitch*.35),max(0,xa):xb]
            if not band.size or (band>0).mean()<.55:continue
            count=round((xb-xa)/pitch)
            if not 1<=count<=6:continue
            if any(abs(k['y']-ymid)<pitch for k in candidates):continue
            # Normalise unmatched quotation marks occasionally read as apostrophes.
            if left.endswith(("”","'",'‘')):left=left[:-1]+'“'
            # A short parallel quotation offers an extra estimate of the character count.
            if left.endswith('“') and re.match(r'^[•·.]*”',right):
                right=right.lstrip('•·.')
                twin=re.search(r'“([一-龥]{2,5})”',right)
                if twin and abs(len(twin.group(1))-count)<=1:
                    count=len(twin.group(1))
                    xb=min(w,max(xb,round(xa+pitch*count)))
            # Use the sharper contrast view inside quoted text if both views see a matching line.
            for txt,xx,yy,ww,hh in alt:
                if abs(xx-x2)<pitch and abs(yy-y2)<pitch and '“' in right and '“' in txt:
                    a=right.partition('“');btxt=txt.partition('“')
                    if len(a[2])==len(btxt[2]):right=a[0]+'“'+btxt[2]
                    break
            above=[row for row in rows if row[2]+row[4]/2<y1 and abs(row[1]-x1)<pitch*2]
            prefix=max(above,key=lambda r:r[2])[0][-28:] if above else ''
            candidates.append(dict(left=left[-32:],right=right[:32],prefix=prefix,n=count,x=xa,end=xb,y=ymid,pitch=float(pitch)))
    return R,candidates[:4]

@functools.lru_cache(1)
def load_text():
    from transformers import BertForMaskedLM
    vocab=(ASSETS/'vocab.txt').read_text().rstrip('\n').split('\n')
    assert len(vocab)==21128
    model=BertForMaskedLM.from_pretrained(str(ASSETS),local_files_only=True).eval()
    return vocab,{t:i for i,t in enumerate(vocab)},model

@torch.inference_mode()
def predict(left,right,n):
    vocab,ids,model=load_text()
    norm=str.maketrans({'“':'"','”':'"','‘':"'",'’':"'"})
    before=[ids.get(c,100) for c in left.translate(norm)];after=[ids.get(c,100) for c in right.translate(norm)]
    inp=torch.tensor([[101]+before+[103]*n+after+[102]])
    start=len(before)+1
    probs=[]
    for _ in range(n):
        logits=model(inp).logits[0,start:start+n]
        dist=logits.softmax(-1)
        dist[inp[0,start:start+n]!=103]=0
        k=dist.argmax().item();idx,tok=divmod(k,len(vocab))
        if not re.fullmatch('[一-龥]',vocab[tok]):return '',0.
        inp[0,start+idx]=tok;probs.append(dist[idx,tok].item())
    return ''.join(vocab[k] for k in inp[0,start:start+n].tolist()),float(np.prod(probs)**(1/n))

def context(im,m):
    if not (ASSETS/'model.safetensors').is_file():return im,[],'未安装中文模型，仅修复纸面'
    R,rows=gaps(im,m)
    if not rows:return im,[],'未找到两侧均可识别的中文行，仅修复纸面'
    h,w=m.shape
    fontpath=next((str(f) for f in [Path('/System/Library/Fonts/Supplemental/Songti.ttc'),Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'),Path('C:/Windows/Fonts/simsun.ttc')] if f.exists()),None)
    alpha=Image.new('L',(w,h));draw=ImageDraw.Draw(alpha);info=[]
    for g in rows:
        # Do not insert unverified attributions before a quotation.
        if re.search(r'(说|指出|表示|写道)[：:“]',g['right'][:10]):continue
        word,p=predict(g['prefix']+g['left'],g['right'],g['n'])
        if not word:continue
        paint=bool(fontpath and p>.08)
        info.append(dict(**g,word=word,score=round(p,3),paint=paint))
        if paint:
            dx=(g['end']-g['x'])/len(word)
            font=ImageFont.truetype(fontpath,round(min(dx,g['pitch'])*.94))
            for j,c in enumerate(word):
                draw.text((g['x']+(j+.5)*dx,g['y']),c,font=font,fill=255,anchor='mm')
    a=cv.warpAffine(np.array(alpha),cv.invertAffineTransform(R),(w,h))
    a=cv.GaussianBlur(a,(3,3),.65).astype(float)/255
    a[m==0]=0
    out=(im*(1-a[:,:,None])+np.array([126,89,13])*a[:,:,None]).astype('uint8')
    return out,info,'蓝色为模型推测，需核对原书' if any(r['paint'] for r in info) else '上下文不足，仅修复纸面'
