"""Offline document scanner. All returned masks are in rectified page coordinates."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from networks import correct_shade, geo_input, load_models


def ordered(points):
    pts=np.asarray(points,np.float32).reshape(4,2)
    center=pts.mean(0)
    seq=pts[np.argsort(np.arctan2(pts[:,1]-center[1],pts[:,0]-center[0]))]
    return np.roll(seq,-np.argmin(seq.sum(1)),axis=0).copy()


def iou(a,b):
    a=cv2.convexHull(np.float32(a)); b=cv2.convexHull(np.float32(b))
    area=max(0,cv2.intersectConvexConvex(a,b)[0])
    return float(area/max(1e-12,cv2.contourArea(a)+cv2.contourArea(b)-area))


def candidates(im):
    h,w=im.shape[:2]
    ratio=min(1,560/max(h,w))
    small=cv2.resize(im,None,fx=ratio,fy=ratio,interpolation=cv2.INTER_AREA)
    sh,sw=small.shape[:2]
    lab=cv2.cvtColor(cv2.GaussianBlur(small,(5,5),1),cv2.COLOR_BGR2LAB)
    edges=cv2.Canny(lab[:,:,0],25,85)
    close=cv2.getStructuringElement(cv2.MORPH_RECT,(5,5))
    masks=[cv2.morphologyEx(edges,cv2.MORPH_CLOSE,close)]
    for channel in cv2.split(lab):
        _,binary=cv2.threshold(channel,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
        for mask in [binary,255-binary]:
            masks.append(cv2.morphologyEx(mask,cv2.MORPH_CLOSE,close))
    found=[]
    for mask in masks:
        contours=cv2.findContours(mask,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)[0]
        for contour in sorted(contours,key=cv2.contourArea,reverse=True)[:10]:
            fraction=cv2.contourArea(contour)/(sw*sh)
            if not .045<fraction<.96:continue
            for eps in [.015,.035,.055]:
                poly=cv2.approxPolyDP(contour,eps*cv2.arcLength(contour,True),True)
                if len(poly)!=4 or not cv2.isContourConvex(poly):continue
                q=ordered(poly)
                if np.min(np.linalg.norm(q-np.roll(q,1,axis=0),axis=1))<.075*min(sh,sw):continue
                border=(q[:,0]<3)|(q[:,0]>sw-4)|(q[:,1]<3)|(q[:,1]>sh-4)
                center=q.mean(0)/[sw,sh]
                thickness=max(2,int(min(sh,sw)*.014))
                polygon=np.zeros((sh,sw),np.uint8);cv2.fillConvexPoly(polygon,q.astype(int),255)
                kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*thickness+1,2*thickness+1))
                inner=cv2.subtract(polygon,cv2.erode(polygon,kernel))
                outer=cv2.subtract(cv2.dilate(polygon,kernel),polygon)
                contrast=np.linalg.norm(np.array(cv2.mean(lab,mask=inner)[:3])-cv2.mean(lab,mask=outer)[:3])/85
                score=min(1,contrast)*.48+min(.6,fraction)*.65-np.linalg.norm(center-.5)*.35-.12*border.sum()
                found.append((float(score),q/ratio))
                break
    return sorted(found,key=lambda x:-x[0])


def locate(im,model=None,cached=None):
    h,w=im.shape[:2]
    options=candidates(im) if cached is None else cached
    if model is None:
        return (options[0][1],'contour') if options else (None,'missing')
    with torch.inference_mode():
        neural=ordered(model(geo_input(im)[None])[0].numpy()*[w,h])
    if not options:
        return neural, 'regression'
    # Validation clips exposed sharply collapsed regressions on similar-color desks.
    # Use the model as a prior when selecting a physically plausible contour.
    quad = max(options, key=lambda item: item[0] + 1.1 * iou(item[1], neural))[1]
    return quad, 'contour+regression'


def rectify(im,q):
    q=ordered(q)
    w=(np.linalg.norm(q[1]-q[0])+np.linalg.norm(q[2]-q[3]))/2
    h=(np.linalg.norm(q[3]-q[0])+np.linalg.norm(q[2]-q[1]))/2
    # SmartDoc uses A4. Preserve measured scale; avoid stretching landscape into portrait.
    aspect=2**.5 if w>h else 2**-.5
    width=max(48,round(np.sqrt(w*h*aspect)));height=max(48,round(width/aspect))
    dest=np.float32([[0,0],[width-1,0],[width-1,height-1],[0,height-1]])
    matrix=cv2.getPerspectiveTransform(q,dest)
    return cv2.warpPerspective(im,matrix,(width,height),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)


def defects(page):
    h,w=page.shape[:2];scale=min(1,600/max(h,w))
    im=cv2.resize(page,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
    sh,sw=im.shape[:2]
    y,cr,cb=cv2.split(cv2.cvtColor(im,cv2.COLOR_BGR2YCrCb))
    hue,sat,val=cv2.split(cv2.cvtColor(im,cv2.COLOR_BGR2HSV))
    skin=np.uint8((cr>135)&(cr<193)&(cb>65)&(cb<134)&(sat>36)&((hue<26)|(hue>170)))*255
    skin=cv2.morphologyEx(skin,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
    hand=np.zeros_like(y)
    count,labels,stats,_=cv2.connectedComponentsWithStats(skin)
    for i in range(1,count):
        x,yy,ww,hh,area=stats[i]
        touches=min(x,yy,sw-x-ww,sh-yy-hh)<max(3,min(sh,sw)*.015)
        if touches and .001<area/(sw*sh)<.18 and ww<.7*sw and hh<.7*sh and area/(ww*hh)>.22:
            hand[labels==i]=255
    hand=cv2.dilate(hand,np.ones((3,3),np.uint8))
    # Estimate the substrate brightness before looking for a localized, smooth positive peak.
    k=max(5,round(min(sh,sw)*.026))|1
    paper=cv2.morphologyEx(y,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(k,k)))
    k=max(9,round(min(sh,sw)*.36))|1
    ambient=cv2.morphologyEx(paper,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(k,k)))
    excess=cv2.GaussianBlur(cv2.subtract(paper,ambient),(0,0),2)
    glare=np.uint8((excess>9)&(paper>194)&(sat<90)&(hand==0))*255
    glare=cv2.morphologyEx(glare,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
    excess=np.where(glare>0,excess,0).astype(np.float32)
    return (cv2.resize(hand,(w,h),interpolation=cv2.INTER_NEAREST),
            cv2.resize(glare,(w,h),interpolation=cv2.INTER_NEAREST),cv2.resize(excess,(w,h)))


def align(reference,target):
    """Match printed content. Reject weak, concentrated or geometrically implausible matches."""
    h,w=target.shape[:2]
    ref=cv2.resize(reference,(w,h))
    scale=min(1,900/max(w,h))
    def scaled(im):
        return cv2.cvtColor(cv2.resize(im,None,fx=scale,fy=scale),cv2.COLOR_BGR2GRAY)
    sift=cv2.SIFT_create(nfeatures=1600)
    ka,da=sift.detectAndCompute(scaled(ref),None);kb,db=sift.detectAndCompute(scaled(target),None)
    if da is None or db is None or len(db)<2:return None
    matches=cv2.BFMatcher().knnMatch(da,db,k=2)
    good=[a for pair in matches if len(pair)==2 for a,b in [pair] if a.distance<.72*b.distance]
    if len(good)<14:return None
    a=np.float32([ka[m.queryIdx].pt for m in good])/scale
    b=np.float32([kb[m.trainIdx].pt for m in good])/scale
    matrix,ok=cv2.findHomography(a,b,cv2.RANSAC,max(1.25,2/scale))
    if matrix is None or ok is None:return None
    inliers=ok.ravel()>0
    if sum(inliers)<12 or inliers.mean()<.55:return None
    if cv2.contourArea(cv2.convexHull(b[inliers]))<.08*w*h:return None
    corners=np.float32([[[0,0],[w,0],[w,h],[0,h]]])
    moved=cv2.perspectiveTransform(corners,matrix)[0]
    if np.max(np.linalg.norm(moved-corners[0],axis=1))>.27*max(w,h):return None
    warped=cv2.warpPerspective(ref,matrix,(w,h))
    valid=cv2.warpPerspective(np.full((h,w),255,np.uint8),matrix,(w,h))
    return warped,valid


def restore(page,shade,references=()):
    hand,glare,excess=defects(page)
    corrected=correct_shade(page,shade)
    saturation=(page.min(2)>=248)&(glare>0)
    # Keep saturated highlights and occluded characters explicitly unresolved.
    missing=(hand>0)|saturation
    preview=np.uint8(np.clip(corrected.astype(np.float32)-excess[:,:,None],0,255))
    if np.any(hand):
        preview=cv2.inpaint(preview,hand,3,cv2.INPAINT_TELEA)
    # Only fill a narrow page margin if the rest of that strip supplies blank-paper evidence.
    unknown_hand=hand>0
    ink=cv2.cvtColor(page,cv2.COLOR_BGR2GRAY)<min(145,np.percentile(page,70)*.68)
    clear=hand==0
    margin=np.zeros(hand.shape,bool)
    for axis in (0,1):
        density=(ink&clear).sum(axis=axis)/np.maximum(1,clear.sum(axis=axis))
        occupied=np.flatnonzero(density>.008)
        if len(occupied)<3:
            continue
        length=len(density)
        low=min(int(length*.10),max(0,int(occupied[0])-3))
        high=max(int(length*.90),min(length,int(occupied[-1])+4))
        if axis==0:
            margin[:,:low]=True; margin[:,high:]=True
        else:
            margin[:low]=True; margin[high:]=True
    margin_fill=unknown_hand&margin
    missing=missing&~margin_fill
    recovered=np.zeros(hand.shape,np.uint8)
    accepted=0
    for ref in references:
        aligned=align(ref,page)
        if aligned is None:continue
        ref,valid=aligned
        rh,rg,_=defects(ref)
        usable=(valid==255)&(rh==0)&(rg==0)&(ref.min(2)<248)
        selected=((hand>0)|(glare>0))&usable&(recovered==0)
        if not np.any(selected):continue
        source=correct_shade(ref,shade)
        preview[selected]=source[selected]
        recovered[selected]=255
        accepted+=1
    unresolved=np.uint8(missing&(recovered==0))*255
    faithful=preview.copy()
    faithful[unresolved>0]=page[unresolved>0]
    return dict(scan=faithful,preview=preview,hand=hand,glare=glare,recovered=recovered,
                unresolved=unresolved,filled_margin=np.uint8(margin_fill&(recovered==0))*255,deshadowed=corrected),accepted


def scan_image(im,corner,shade,refs=()):
    q,method=locate(im,corner)
    page=rectify(im,q)
    pages=[rectify(r,locate(r,corner)[0]) for r in refs]
    images,accepted=restore(page,shade,pages)
    images['rectified']=page
    overlay=im.copy()
    cv2.polylines(overlay,[q.astype(int)],True,(60,210,80),max(2,im.shape[0]//240))
    images['outline']=overlay
    return images,dict(corners=q.tolist(),geometry=method,references=len(refs),used_references=accepted,
                       unresolved_pixels=int(np.count_nonzero(images['unresolved'])))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input',type=Path)
    parser.add_argument('--reference',action='append',type=Path,default=[])
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    torch.set_num_threads(2)
    corner,shade=load_models()
    refs=[]
    if args.input.suffix.lower() in {'.avi','.mp4','.mov'}:
        cap=cv2.VideoCapture(str(args.input))
        ok,im=cap.read()
        if not ok:raise SystemExit('Cannot decode video')
        for index in np.linspace(1,max(1,int(cap.get(cv2.CAP_PROP_FRAME_COUNT))-1),7,dtype=int):
            cap.set(cv2.CAP_PROP_POS_FRAMES,int(index))
            ok,frame=cap.read()
            if ok:refs.append(frame)
        cap.release()
    else:
        im=cv2.imread(str(args.input))
    refs.extend(cv2.imread(str(p)) for p in args.reference)
    if im is None or any(r is None for r in refs):raise SystemExit('Cannot read input or reference')
    images,meta=scan_image(im,corner,shade,refs)
    args.out.mkdir(parents=True,exist_ok=True)
    for name,img in images.items():
        if not cv2.imwrite(str(args.out/(name+'.png')),img):raise IOError(name)
    (args.out/'scan.json').write_text(json.dumps(meta,indent=2))
    print(json.dumps(meta,indent=2))

if __name__=='__main__':main()
