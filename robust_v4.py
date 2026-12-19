"""Annotation sensitivity and paired document-cluster bootstrap; not a second human label."""
from ablate_v4 import *
from demo_v4 import candidates
from finger import mask
def run():
    torch.set_num_threads(3);cv2.setNumThreads(1)
    nets=candidates();rows=[]
    for info,im,m in corpus():
        if info['split']!='test' or not m.any():continue
        for k in ['v3','partial','replay']:
            pred=mask(im,nets[k]);kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5))
            scores={a:metrics(pred,b)['iou'] for a,b in [('erode',cv2.erode(m,kernel)),('base',m),('dilate',cv2.dilate(m,kernel))]}
            rows.append(dict(key=info['key'],group=info['group'],model=k,**scores))
    write('sensitivity.csv',rows)
    groups=sorted(set(r['group'] for r in rows))
    res={}
    ix=np.random.default_rng(41).integers(0,len(groups),(10000,len(groups)))
    for k in ('v3','partial','replay'):
        t=[r for r in rows if r['model']==k];s=np.array([[r['base'] for r in t if r['group']==g] for g in groups],dtype=object)
        a=np.array([sum(v) for v in s]);b=np.array([len(v) for v in s])
        res[k]=a[ix].sum(1)/b[ix].sum(1)
        print(k,[round(np.mean([r[p] for r in t]),4) for p in ['erode','base','dilate']],np.percentile(res[k],[2.5,97.5]))
    print('groups',len(groups),'partial - v3',np.percentile(res['partial']-res['v3'],[2.5,97.5]))
if __name__=='__main__':run()
