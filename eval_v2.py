"""Fixed evaluations; full-resolution page macro averages. Requires tesseract eng."""
from train_v2 import *
from finger import mask,load,recover
from fixtures import fixture,corrupt
import subprocess
def write(name,rows):
    with open(OUT/(name+'.csv'),'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def score(pred,m):
    return float(((pred>0)&(m>0)).sum()/((pred>0)|(m>0)).sum())
def avg(rows,cols):
    return {key:float(np.mean([r[key] for r in rows])) for key in cols}
def segmentation():
    nets=dict(rule=None,v1=load(),template=load('template'),v2=load('v2'))
    hands=pool('test');docs=papers('test');rows=[];neg=[]
    for k,b in enumerate(docs):
        row={'bg':b}
        for name,net in nets.items():row[name]=float((mask(paper(b),net)>0).mean())
        neg.append(row)
    for i,path in enumerate(hands):
        seed=44000+i;side=i%4
        key=docs[(i//4+6*side)%len(docs)]
        for bg,base in [('template',clean_page(seed)[0]),('OSR',paper(key))]:
            x,m=add(base,path,side,np.random.default_rng(seed))
            row=dict(seed=seed,photo=path.stem,background=bg,document=key if bg=='OSR' else '',edge=['left','top','right','bottom'][side])
            for name,net in nets.items():row[name]=score(mask(x,net),m)
            rows.append(row)
    write('background',rows);write('negative',neg)
    result={bg:avg([r for r in rows if r['background']==bg],nets) for bg in ['template','OSR']}
    result['negative_fraction']=avg(neg,nets)
    for edge in ('left','top','right','bottom'):
        result[edge]=avg([r for r in rows if r['edge']==edge and r['background']=='OSR'],nets)
    print(result,flush=True)
    (OUT/'segmentation.json').write_text(json.dumps(result,indent=2))
def read(a):
    im=cv2.resize(a,None,fx=3,fy=3,interpolation=cv2.INTER_CUBIC)
    return subprocess.check_output(['tesseract','stdin','stdout','-l','eng','--psm','7','-c','tessedit_char_whitelist=0123456789'],input=cv2.imencode('.png',im)[1].tobytes(),stderr=subprocess.DEVNULL).decode().strip()
def numbers():
    hands=pool('test');net=load('v2');rows=[]
    for i in range(120):
        seed=55000+i;rng=np.random.default_rng(seed)
        base=clean_page(seed)[0];side=i%4
        cx,cy=[(65,331),(234,46),(403,331),(234,616)][side]
        roi=np.s_[cy-23:cy+23,cx-59:cx+59]
        text=str(rng.integers(1000,10000));base[roi]=base[0,0]
        cv2.putText(base,text,(cx-40,cy+11),cv2.FONT_HERSHEY_SIMPLEX,1,(30,30,30),2,cv2.LINE_AA)
        page,m=add(base,hands[i],side,rng,331 if side%2==0 else 234,125)
        ref,_=add(base,hands[i+120],(side+2)%4,rng)
        angle=rng.uniform(-2,2)
        ref=cv2.warpAffine(ref,cv2.getRotationMatrix2D((234,331),angle,1.005),(468,662),borderMode=cv2.BORDER_REFLECT)
        result=recover(page,net,ref,check=True)
        truth=m>0;ink=base.max(2)<130;other=~truth&ink
        assert (truth&ink)[roi].any()
        row=dict(seed=seed,side=['left','top','right','bottom'][side],code=text,angle=float(angle),source=hands[i].stem,reference=hands[i+120].stem,
                 iou=score(result['mask'],m),used=int(result['used'].any()),clean_ocr=read(base[roi]))
        for name,img in [('input',page),('preview',result['preview']),('paired',result['scan'])]:
            err=np.abs(img.astype(float)-base)
            row[name+'_mae']=float(err[truth].mean())
            row[name+'_ink']=float(err[truth&ink].mean())
            row[name+'_ocr']=read(img[roi]);row[name+'_exact']=int(row[name+'_ocr']==text)
            row[name+'_outside_change']=float((np.abs(img.astype(float)-page).max(2)[other]>30).mean())
        rows.append(row)
        if i%20==0:print(i,row,flush=True)
        if i<8:
            for k,img in dict(clean=base,page=page,ref=ref,**result).items():cv2.imwrite(str(OUT/f'{seed}_{k}.png'),img)
    write('numbers',rows)
    summary=avg(rows,[k for k in rows[0] if k.endswith(('_mae','_ink','_exact','_outside_change')) or k in ('iou','used')])
    summary['clean_exact']=sum(r['clean_ocr']==r['code'] for r in rows)/len(rows)
    summary['n']=len(rows);summary['paired_wins']=sum(r['paired_mae']<r['preview_mae'] for r in rows)
    (OUT/'numbers.json').write_text(json.dumps(summary,indent=2));print(summary)
def legacy():
    net=load('v2');hold=sorted((ROOT/'data/fingertips').glob('*.png'))[67:]
    assert len(hold)==67
    rows=[]
    for s in range(620,680):
        clean,_,page,ref,m,_=fixture(s,hold,False)
        two=recover(page,net,ref,check=True)
        def mae(a):return float(np.abs(a.astype(float)-clean)[m>0].mean())
        rows.append(dict(seed=s,iou=score(two['mask'],m),preview=mae(two['preview']),paired=mae(two['scan']),used=int(two['used'].any())))
        if s in (623,626):
            for k,img in dict(clean=clean,page=page,ref=ref,rule=mask(page,None),truth=m,single=recover(page,net)['scan'],**two).items():
                cv2.imwrite(str(OUT/f'{s}_{k}.png'),img)
    write('legacy',rows);print(avg(rows,['iou','preview','paired','used']))
if __name__=='__main__':
    cv2.setNumThreads(1);torch.set_num_threads(2)
    for task in (sys.argv[1:] or ['legacy','numbers','segmentation']):
        dict(legacy=legacy,numbers=numbers,segmentation=segmentation)[task]()
