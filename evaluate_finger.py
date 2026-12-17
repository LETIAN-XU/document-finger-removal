"""Paired evaluation. Clean pages and alpha masks are used for scoring only."""
import csv,json
from finger import *
from fixtures import fixture

def evaluate():
    torch.set_num_threads(2);cv2.setNumThreads(1)
    net=load();files=sorted((ROOT/'data/fingertips').glob('*.png'))
    assert len(files)==134
    hold=files[67:];rows=[]
    for s in range(620,680):
        clean,_,page,ref,truth,_=fixture(s,hold,with_glare=False)
        m=truth>0
        def mae(x,roi=m):
            return float(np.abs(x.astype(float)-clean)[roi].mean())
        def iou(mask):
            return float((m&(mask>0)).sum()/(m|(mask>0)).sum())
        one=recover(page,net);two=recover(page,net,ref)
        ink=m&(clean.max(2)<130)
        def ink_error(img):
            return mae(img,ink) if ink.any() else None
        rows.append(dict(seed=s,primary=hold[s%67].stem,reference=hold[(s+11)%67].stem,
              rule_iou=iou(mask(page,None)),net_iou=iou(one['mask']),input_mae=mae(page),
              inpaint_mae=mae(one['preview']),single_mae=mae(one['scan']),paired_mae=mae(two['scan']),
              outside_mae=mae(two['scan'],~m),covered=float((m&(two['used']>0)).sum()/m.sum()),
              ink_preview=ink_error(one['preview']),ink_paired=ink_error(two['scan']),clean_mask=int(np.count_nonzero(mask(clean,net)))))
        if s in (623,626,627,632,640,650):
            for k,v in dict(page=page,ref=ref,truth=truth,clean=clean,rule=mask(page,None),single=one['scan'],**two).items():
                cv2.imwrite(str(ROOT/'results'/f'{s}_{k}.png'),v)
    with (ROOT/'results/test.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    summary={k:float(np.mean([r[k] for r in rows if r[k] is not None])) for k in list(rows[0])[3:]}
    summary.update(n=len(rows),ink_n=sum(r['ink_preview'] is not None for r in rows),better_than_single=sum(r['paired_mae']<r['single_mae'] for r in rows),
                   better_than_inpaint=sum(r['paired_mae']<r['inpaint_mae'] for r in rows))
    (ROOT/'results/metrics.json').write_text(json.dumps(summary,indent=2))
    print(summary)
if __name__=='__main__':evaluate()
