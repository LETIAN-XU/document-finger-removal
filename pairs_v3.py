"""Controlled OCR comparison. Raw second frame, plus registration-only control."""
from eval_v2 import *
from scan import align
from concurrent.futures import ThreadPoolExecutor
import os
os.environ['OMP_THREAD_LIMIT']='1'
out=ROOT/'results/v3';out.mkdir(exist_ok=True)
def distance(a,b):
    d=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        u=[i]
        for j,y in enumerate(b,1):u.append(min(u[-1]+1,d[j]+1,d[j-1]+(x!=y)))
        d=u
    return d[-1]
def roi_at(side):
    x,y=[(65,331),(234,46),(403,331),(234,616)][side]
    return x,y,np.s_[y-23:y+23,x-59:x+59]
def run(dual,edge=False):
    from edge_v3 import load_edge
    hands=pool('test');net=load_edge() if edge else load('v2');rows=[]
    old=list(csv.DictReader((OUT/'numbers.csv').open())) if (OUT/'numbers.csv').exists() else []
    for i in range(120):
        seed=(85000 if dual else 55000)+i;rng=np.random.default_rng(seed);base=clean_page(seed)[0];s=i%4;t=(s+2)%4
        codes=[];areas=[]
        for side in ([s,t] if dual else [s]):
            x,y,roi=roi_at(side);text=str(rng.integers(1000,10000));codes.append(text);areas.append(roi)
            base[roi]=base[0,0];cv2.putText(base,text,(x-40,y+11),cv2.FONT_HERSHEY_SIMPLEX,1,(30,30,30),2,cv2.LINE_AA)
        center=331 if s%2==0 else 234
        a,m=add(base,hands[i],s,rng,center,125)
        b,n=add(base,hands[i+120],t,rng,center if dual else None,125 if dual else None)
        angle=rng.uniform(-2,2)
        if not dual and old:assert codes[0]==old[i]['code'] and abs(angle-float(old[i]['angle']))<1e-9
        if dual:assert ((n>0)&(base.max(2)<130))[areas[1]].any()
        b=cv2.warpAffine(b,cv2.getRotationMatrix2D((234,331),angle,1.005),(468,662),borderMode=cv2.BORDER_REFLECT)
        result=recover(a,net,b,check=True);ab=align(b,a) if not edge else None
        choice='first' if result['mask'].sum()<=mask(b,net).sum() else 'second'
        ims=dict(clean=base,first=a,second=b,aligned=ab[0] if ab else b,fusion=result['scan'])
        if edge:ims={'fusion':result['scan']}
        row=dict(seed=seed,truth='|'.join(codes),selected=choice,registered=int(ab is not None))
        for k,im in ims.items():
            values=list(ex.map(read,[im[r] for r in areas]))
            row[k]='|'.join(values);row[k+'_ok']=int(codes==values);row[k+'_edits']=sum(map(distance,codes,values))
            if dual and i<4 and not edge:cv2.imwrite(str(out/f'{seed}_{k}.png'),im)
        if edge:row.pop('selected');row.pop('registered')
        else:
            for suffix in ('','_ok','_edits'):row['select'+suffix]=row[choice+suffix]
        rows.append(row)
        if i%20==0:print(dual,i,flush=True)
    name='dual' if dual else 'single'
    if edge:name+='_v3'
    with (out/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    summary={k:dict(exact=sum(r[k+'_ok'] for r in rows),cer=sum(r[k+'_edits'] for r in rows)/(len(rows)*len(codes)*4)) for k in (list(ims) if edge else [*ims,'select'])}
    print(summary,flush=True);(out/(name+'.json')).write_text(json.dumps(summary,indent=2))
if __name__=='__main__':
    torch.set_num_threads(2);cv2.setNumThreads(1)
    with ThreadPoolExecutor(4) as ex:
        run(False,'--edge' in sys.argv);run(True,'--edge' in sys.argv)
