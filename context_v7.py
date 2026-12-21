"""Single-page Chinese infill. Preserve the observed page, explain abstentions."""
import math,re
from pathlib import Path
import cv2 as cv,numpy as np,torch
from PIL import Image,ImageFont,ImageDraw
from context_v5 import gaps,read_lines,load_text,ASSETS
from document_v6 import angle_of_text,flatten_light

HAN=re.compile(r'[一-鿿]')
ATTR=re.compile(r'^.{0,5}(?:说|指出|表示|写道|强调|认为)[：:“「]')
def han(s):return len(HAN.findall(s))
def view(im,m):
    h,w=m.shape
    T=cv.getRotationMatrix2D((w/2,h/2),angle_of_text(im),1.)
    W,H=np.ceil(np.abs(T[:,:2])@[w,h]).astype(int)
    T[:,2]+=[(W-w)/2,(H-h)/2]
    gray=cv.warpAffine(cv.cvtColor(flatten_light(im),cv.COLOR_BGR2GRAY),T,(W,H),borderValue=255)
    ma=cv.warpAffine(m,T,(W,H),flags=cv.INTER_NEAREST)
    return T,gray,ma

def rows_for_page(gray):
    result=[]
    for t,x,y,w,h in read_lines(gray):
        t=re.sub(r'\s+','',t)
        if han(t)<4 or w<50:continue
        pitch=w/max(1,len(t))
        if not 8<=pitch<=150:continue
        result.append((t,x,y,w,h))
    return sorted(result,key=lambda r:r[2]+r[4]*.5)

def tails(page,ma,T):
    # Locate the right edge of the local text column, excluding page furniture.
    out=[]
    for t,x,y,w,h in page:
        if han(t)<7 or re.search('[。！？；：]$',t):continue
        cy=y+h/2
        neighbors=[r for r in page if abs(r[1]-x)<w*.19 and abs(r[2]+r[4]*.5-cy)<w*.95
                   and len(r[0])>=10 and not re.search(r'[0-9]$',r[0])]
        if len(neighbors)<4:continue
        pitch=float(np.median([q[3]/len(q[0]) for q in neighbors]))
        if not .66*pitch<w/len(t)<1.35*pitch:continue
        ends=[q[1]+q[3] for q in neighbors]
        edge=np.percentile(ends,80)
        good=[e for e in ends if abs(e-edge)<pitch*.95]
        if len(good)<3:continue
        edge=round(float(np.median(good)))
        # Line boxes include slant. Refine y using the text projection next to the gap.
        xc=x+w; yc=round(cy)
        if not 0<=yc<len(ma) or edge-xc<.68*pitch:continue
        s=max(1,round(.32*pitch));lo=max(0,yc-s);hi=min(len(ma),yc+s)
        section=ma[lo:hi,max(0,xc-round(pitch*1.6)):edge]
        if section.size==0:continue
        idx=np.where((section>0).mean(0)>.43)[0]
        if not idx.size:continue
        start=max(0,xc-round(pitch*1.6))+int(idx[0])
        if start>xc+.94*pitch:continue
        before_trim=t
        if start<xc-.60*pitch:
            drop=min(len(t)-1,round((xc-start)/pitch))
            t=t[:-drop];xc-=round(drop*pitch)
        xa=round(max(xc-.22*pitch,min(start,xc+.35*pitch)))
        occupancy=float((ma[lo:hi,xa:edge]>0).mean())
        if occupancy<.53:continue
        length=(edge-xa)/pitch
        n=round(length)
        if not 1<=n<=16:continue
        following=[r for r in page if abs(r[1]-x)<pitch*1.65 and .9*pitch<r[2]+r[4]/2-cy<2.8*pitch]
        nxt=min(following,key=lambda r:r[2],default=None)
        right=nxt[0][:26] if nxt else ''
        if nxt:
            # Do not bring another occlusion or a line number into the evidence.
            right=re.sub(r'\d+$','',right)
        out.append((T,ma,dict(left=t[-30:],right=right,prefix='',x=xa,end=edge,y=yc,n=n,pitch=pitch,
                     method='wrap',observed=before_trim[-30:],uncertain=abs(length-n)>.34 or occupancy<.76,coverage=round(occupancy,2))))
    return out

@torch.inference_mode()
def fill(left,right,n):
    """Confidence-ordered decoding with two beam candidates per gap."""
    vocab,ids,model=load_text()
    norm=str.maketrans({'“':'"','”':'"','‘':"'",'’':"'"})
    def encode(s):return [ids.get(c,100) for c in s.translate(norm)]
    a=encode(left[-54:]);b=encode(right[:35])
    start=len(a)+1
    inp=torch.tensor([[101]+a+[103]*n+b+[102]])
    paths=[(inp[0],0.,1.)]
    for k in range(n):
        data=torch.stack([x[0] for x in paths])
        states=model.bert(data).last_hidden_state[:,start:start+n]
        logits=model.cls(states)
        probs=logits.softmax(-1)
        probs[data[:,start:start+n]!=103]=0
        options=[]
        for j,(seq,score,weak) in enumerate(paths):
            pos=int(probs[j].amax(1).argmax())
            vals,tokens=probs[j,pos].topk(12)
            for val,tok in zip(vals.tolist(),tokens.tolist()):
                if not HAN.fullmatch(vocab[tok]) or val<.002:continue
                y=seq.clone();y[start+pos]=tok
                options.append((y,score+math.log(val),min(weak,val)))
        if not options:return []
        paths=sorted(options,key=lambda x:-x[1])[:2]
    return [(''.join(vocab[v] for v in seq[start:start+n]),math.exp(sc/n),weak) for seq,sc,weak in paths]

def attribution(im,g,page):
    # Only look for a possible speaker in visible text. Never print a name on the page.
    n=g['n']
    if n not in [2,3,4]:return '',''
    gray=cv.cvtColor(im,cv.COLOR_BGR2GRAY)
    regions=[r for r in page if r[3]>gray.shape[1]*.35]
    if not regions:return '',''
    # Cropping to the text column gives a second OCR reading of the visible source.
    start=max(0,round(np.median([r[1] for r in regions])-.9*g['pitch']))
    raw=read_lines(gray[:max(1,round(gray.shape[0]*.67)),start:])
    matches=[]
    for t,*_ in raw+regions:
        for m in re.finditer(r'(?:^|[。！？])([一-鿿]{%d})(指出|强调|表示|写道|说)[，：:“]'%n,t):
            matches.append((m[1],m[2],t))
    if not matches:return '',''
    v,verb,line=matches[0]
    # OCR can confuse visually similar characters. Correct only a final glyph for display,
    # never silently substitute it into the source or claim it was read.
    guess=fill(v[:-1],verb+line.split(verb,1)[-1][:18],1)
    if guess and guess[0][1]>.85 and guess[0][0]!=v[-1]:
        return v[:-1]+guess[0][0],'同页 OCR 读作“'+v+verb+'”，末字可能误识。引语署名仅供核查'
    return v,'同页出现“'+v+verb+'”，不能确定两处为同一人'
def draw_word(out,ma,T,g,fontpath):
    H,W=ma.shape;h,w=out.shape[:2]
    dx=(g['end']-g['x'])/g['n']
    size=round(min(dx,g['pitch'])*.91)
    if size<8:return False
    font=ImageFont.truetype(fontpath,size)
    alpha=Image.new('L',(W,H));d=ImageDraw.Draw(alpha)
    for j,c in enumerate(g['word']):
        d.text((g['x']+(j+.5)*dx,g['y']),c,font=font,fill=255,anchor='mm')
    ink=np.array(alpha)
    if not ink.any() or (ink[ma==0].sum()/ink.sum())>.12:return False
    a=cv.warpAffine(ink,cv.invertAffineTransform(T),(w,h))
    return a
def compact_inline(gray,ma,page):
    """Re-read both flanks independently when a small gap merges into one OCR box."""
    if not page:return []
    p=float(np.median([w/len(t) for t,x,y,w,h in page]))
    if p<10:return []
    H,W=ma.shape
    result=[]
    for x,y,w,h,area in cv.connectedComponentsWithStats(ma)[2][1:]:
        if not (.62*p<w<7.5*p and .58*p<h<2.05*p and area>.56*w*h):continue
        mid=round(y+h/2)
        if x<2*p or W-x-w<2*p:continue
        top=max(0,round(mid-.75*p));bot=min(H,round(mid+.75*p))
        def flank(l,r,last):
            patch=gray[top:bot,l:r]
            patch=cv.copyMakeBorder(patch,15,15,15,15,cv.BORDER_CONSTANT,value=255)
            lines=[z for z in read_lines(patch) if han(z[0])>=2]
            if not lines:return None
            text,lx,ly,lw,lh=max(lines,key=lambda z:z[1]+z[3]) if last else min(lines,key=lambda z:z[1])
            delta=r-l-(lx+lw-15) if last else lx-15
            if delta>p*.85:return None
            return text.replace(' ',''),lw/len(text)
        left=flank(max(0,round(x-26*p)),x,True)
        right=flank(x+w,min(W,round(x+w+26*p)),False)
        if not left or not right:continue
        pitch=float(np.median([p,left[1],right[1]]))
        n=round(w/pitch)
        if not 1<=n<=7:continue
        result.append(dict(x=int(x),end=int(x+w),y=mid,n=n,pitch=pitch,left=left[0],right=right[0],
                           prefix='',method='inline',uncertain=abs(w/pitch-n)>.31))
        if len(result)>=4:break
    return result

def context(im,m,original=None):
    if not m.any():return im,[],'未检测到遮挡'
    from multi_v7 import split_regions,owner,parallel_hint
    labels,groups=split_regions(m)
    T,gray,ma=view(im,m)
    page=rows_for_page(gray)
    regions=[(T,ma,g) for g in compact_inline(gray,ma,page)]
    def occupied(t,g):
        center=cv.invertAffineTransform(t)@np.array([(g['x']+g['end'])/2,g['y'],1])
        for u,_,r in regions:
            x,y=u@np.r_[center,1]
            if abs(y-r['y'])<r['pitch'] and r['x']-r['pitch']<x<r['end']+r['pitch']:return True
        return False
    for group in groups or [None]:
        sub=m if len(groups)<2 else np.uint8(labels==group['component'])*255
        R,local=gaps(im,sub)
        if not local:continue
        mr=cv.warpAffine(m,R,m.shape[::-1],flags=cv.INTER_NEAREST)
        for g in local:
            if occupied(R,g):continue
            g.update(method='inline',uncertain=False)
            regions.append((R,mr,g))
    for t,mask,g in tails(page,ma,T):
        # An observed suffix on the same line takes priority over an inferred line wrap.
        if occupied(t,g):continue
        regions.append((t,mask,g))
    if not regions:return im,[],'未定位到与中文正文重合的缺口'
    has_model=(ASSETS/'model.safetensors').is_file()
    fontpath=next((str(f) for f in [Path('/System/Library/Fonts/Supplemental/Songti.ttc'),Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'),Path('C:/Windows/Fonts/simsun.ttc')] if f.exists()),None)
    out=im.copy();info=[]
    for t,mask,g in regions:
        g['region']=owner(labels,groups,t,g)
        p=g['pitch']
        g['bounds']=cv.transform(np.float32([[[xx,yy] for xx,yy in [(g['x']-p,g['y']-p),(g['end']+p,g['y']-p),(g['end']+p,g['y']+p),(g['x']-p,g['y']+p)]]]),cv.invertAffineTransform(t))[0].round().astype(int).tolist()
        g.update(word='',reason='',paint=False,score=0.)
        info.append(g);n=g['n']
        if not g['right']:
            text=g.get('observed',g['left'])
            hint=parallel_hint(text)
            if hint and len(hint)<=n:
                g.update(left=text,word=hint,partial=True,reason='按前一句的并列句式推测开头，后文不可见，无法确认整行')
            else:g['reason']='缺少下一行，无法核对后文'
            continue
        if n>6:g['reason']='缺口较长，超过短语模型的 6 字范围';continue
        if not has_model:g['reason']='未安装中文模型';continue
        if ATTR.search(g['right']):
            g['word'],why=attribution(im,g,page)
            g['reason']=why or '可能为引语署名，同页未找到可核实的姓名'
            g['method']='name';continue
        if re.search(r'(?:身份证|学号|账号|金额|编号|电话|姓名|日期)[:：]?$|\d$',g['left']) or re.match('[0-9年月日]',g['right']):
            g['reason']='涉及个人信息、编号或日期，保留空缺';continue
        options=fill(g['prefix']+g['left'],g['right'],n)
        if not options:g['reason']='未找到合适的连续汉字';continue
        word,score,weak=options[0]
        runner=options[1][1] if len(options)>1 else 0.
        g['score']=round(score,3)
        if score<.50 or weak<.04 or len(set(word))==1 and n>1:
            g['reason']='模型对缺字的判断分歧较大';continue
        if g['method']=='wrap' and score<.80:
            g['reason']='跨行候选不稳定，保留空缺';continue
        g['word']=word
        if original is not None and g['method']=='wrap' and score>=.8 and weak>=.6:
            from glyphs_v7 import match
            observed=cv.warpAffine(cv.cvtColor(original,cv.COLOR_BGR2GRAY),T,gray.shape[::-1],borderValue=255)
            found=match(gray,observed,ma,g,page)
            if found:
                ink,sim,location=found
                a=cv.warpAffine(ink,cv.invertAffineTransform(T),m.shape[::-1]).astype(float)/255
                a[m==0]=0
                out=np.uint8(np.rint(out*(1-a[:,:,None])+np.array([160,90,15])*a[:,:,None]))
                g.update(paint=True,similarity=sim,reason='同页范字经 OCR 复核，与原图残笔对齐。蓝色为补入笔画')
                continue
        if g['uncertain']:g['reason']='字数或遮挡边界不确定，仅供参考';continue
        parallel=g['left'].endswith('“') and re.search('”[和与及]“',g['right'])
        if score<(.52 if parallel else .8) or weak<.15 or runner>.78*score:
            g['reason']='语言线索不足，仅展示候选';continue
        if g['method']=='wrap':
            g['reason']='依靠下一行推测，缺少同页字形佐证';continue
        if not fontpath:g['reason']='缺少中文字体';continue
        a=draw_word(out,mask,t,g,fontpath)
        if a is False:g['reason']='笔画可能超出可修补区域';continue
        a=cv.GaussianBlur(a,(3,3),.65).astype(float)/255;a[m==0]=0
        out=np.uint8(np.rint(out*(1-a[:,:,None])+np.array([150,88,12])*a[:,:,None]))
        g['paint']=True;g['reason']='模型根据前后文推测，需核对原书'
    count=sum(g['paint'] for g in info)
    return out,info,f'定位到 {len(info)} 处疑似缺字，{count} 处标蓝。下方可查看上下文和依据。'
