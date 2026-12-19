"""Exploratory diagnostics only. We reviewed the FairScan aggregate before specifying these."""
from real_v2 import *
import sys
def run(archive):
    torch.set_num_threads(2);cv2.setNumThreads(1)
    net=finger.load('v2')
    output=ROOT/'results/v2'
    records=[]
    with ZipFile(archive) as z:
        for row in json.loads(ANNOTATIONS.read_text())['samples']:
            _,page,truth=read_sample(z,row)
            rule=finger.mask(page,None)
            v2=finger.mask(page,net)
            fraction=float((truth>0).mean())
            a=dict(id=row['id'],group=row['group'],area=fraction)
            for label,pred in [('rule',rule),('network',v2),('intersection',rule&v2)]:
                m=score(truth,pred)
                a[label+'_iou']=m.get('iou')
                a[label+'_area']=m['pred_fraction']
                a[label+'_recall']=m.get('recall')
            records.append(a)
    with (output/'exploratory.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    for label,subset in [('small',[r for r in records if 0<r['area']<.0025]),('larger',[r for r in records if r['area']>=.0025]),('positives',[r for r in records if r['area']>0]),('negative',[r for r in records if r['area']==0])]:
        print(label,len(subset),{k:round(mean(x[k] for x in subset),5) for k in records[0] if k not in ('id','group') and subset[0][k] is not None})
if __name__=='__main__':run(sys.argv[1])
