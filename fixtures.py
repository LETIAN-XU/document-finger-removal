"""Known-text test pages and photographic fingertip textures with stored masks."""
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from networks import ROOT

def fingertip_materials():
    out=ROOT/'data/fingertips'
    out.mkdir(exist_ok=True)
    for file in sorted((ROOT/'data/hands/images/train').glob('*.jpg')):
        im=cv2.imread(str(file))
        h,w=im.shape[:2]
        label=ROOT/'data/hands/labels/train'/file.with_suffix('.txt').name
        fields=list(map(float,label.read_text().splitlines()[0].split()))
        pts=np.array(fields[5:]).reshape(-1,3)
        pts[:,:2]*=[w,h]
        # Favor an extended index or middle finger, limiting background contamination.
        fingers=[]
        for start in (5,9,13):
            base,pip,dip,tip=pts[start:start+4,:2]
            length=np.linalg.norm(tip-pip)
            if length>9 and length>.75*(np.linalg.norm(pip-dip)+np.linalg.norm(dip-tip)):
                fingers.append((length,pip,tip))
        if not fingers:continue
        length,pip,tip=max(fingers,key=lambda x:x[0])
        unit=(tip-pip)/length
        normal=np.array([-unit[1],unit[0]])
        src=np.float32([pip,tip,pip+normal*length])
        dst=np.float32([[2,28],[90,28],[2,116]])
        matrix=cv2.getAffineTransform(src,dst)
        patch=cv2.warpAffine(im,matrix,(103,57))
        # Use the fingertip's measured colors as GrabCut foreground seeds.
        init=np.full((57,103),cv2.GC_BGD,np.uint8)
        cv2.ellipse(init,(29,28),(70,19),0,0,360,cv2.GC_PR_FGD,-1)
        cv2.line(init,(1,28),(82,28),cv2.GC_FGD,5)
        bg=np.zeros((1,65),np.float64);fg=bg.copy()
        cv2.setRNGSeed(41)
        cv2.grabCut(patch,init,None,bg,fg,3,cv2.GC_INIT_WITH_MASK)
        alpha=np.uint8((init==cv2.GC_FGD)|(init==cv2.GC_PR_FGD))*255
        if not 750<np.count_nonzero(alpha)<3800:continue
        cv2.imwrite(str(out/(file.stem+'.png')),np.dstack((patch,alpha)))
    return sorted(out.glob('*.png'))


def clean_page(seed):
    rng=np.random.default_rng(seed)
    w,h=468,662
    gray=int(rng.integers(201,230))
    img=Image.new('RGB',(w,h),(gray+3,gray+2,gray))
    draw=ImageDraw.Draw(img)
    font_path='/System/Library/Fonts/Supplemental/Arial.ttf'
    try:
        font=ImageFont.truetype(font_path,17)
        title=ImageFont.truetype(font_path,27)
    except OSError:
        font=ImageFont.load_default(size=17);title=ImageFont.load_default(size=27)
    text=['Document scan study']
    draw.text((30,27),text[0],font=title,fill=(38,45,58))
    draw.line((30,74,w-30,74),fill=(93,110,122),width=2)
    names=['Signal','Paper','Sensor','Camera','Report','Sample','Output','Metric']
    verbs=['records','contains','measures','includes','compares']
    for i in range(15):
        line=f'{rng.choice(names)} {rng.choice(verbs)} {rng.integers(100,999)} units in set {i+1}.'
        text.append(line)
        draw.text((30,91+i*34),line,font=font,fill=(43,45,48))
    last=f'Archive {seed:05d}'
    draw.text((30,618),last,font=font,fill=(72,77,83))
    text.append(last)
    return cv2.cvtColor(np.asarray(img),cv2.COLOR_RGB2BGR),'\n'.join(text)


def corrupt(page,seed,patch,with_glare=True):
    rng=np.random.default_rng(seed)
    h,w=page.shape[:2]
    hand=np.zeros((h,w),np.uint8)
    finger=cv2.imread(str(patch),cv2.IMREAD_UNCHANGED)
    width=int(rng.integers(85,142));height=round(width*finger.shape[0]/finger.shape[1])
    finger=cv2.resize(finger,(width,height))
    y=int(rng.integers(90,h-120));left=bool(rng.integers(2))
    if not left:finger=np.fliplr(finger)
    x=0 if left else w-width
    color=page.copy()
    alpha=finger[:,:,3:4]/255
    roi=color[y:y+height,x:x+width]
    roi[:]=np.uint8(roi*(1-alpha)+finger[:,:,:3]*alpha)
    hand[y:y+height,x:x+width]=np.uint8(alpha[:,:,0]>.5)*255
    if not with_glare: return color,hand,np.zeros_like(hand)
    yy,xx=np.ogrid[:h,:w]
    cx=int(rng.integers(w//3,2*w//3));cy=int(rng.integers(100,h-100))
    sx,sy=rng.uniform(24,47),rng.uniform(25,58)
    amplitude=(62,132,275)[seed%3]
    light=amplitude*np.exp(-.5*(((xx-cx)/sx)**2+((yy-cy)/sy)**2))
    image=np.uint8(np.clip(color.astype(float)+light[:,:,None],0,255))
    mask=np.uint8(light>12)*255
    # The ground truth for fully clipped ink is computed from the clean page only during evaluation.
    return image,hand,mask


def fixture(seed,materials,with_glare=True):
    page,text=clean_page(seed)
    im,hand,glare=corrupt(page,seed,materials[seed%len(materials)],with_glare)
    ref,_,_=corrupt(page,seed+709,materials[(seed+11)%len(materials)],with_glare)
    h,w=im.shape[:2]
    matrix=cv2.getRotationMatrix2D((w/2,h/2),1.1,1.005)
    ref=cv2.warpAffine(ref,matrix,(w,h),borderMode=cv2.BORDER_REFLECT)
    return page,text,im,ref,hand,glare

if __name__=='__main__':
    print('Materials:',len(fingertip_materials()))
