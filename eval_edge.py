from train_edge import *
from real_v2 import read_sample,ZipFile
from finger import load,mask
from edge_v3 import load_edge
def evaluate(path):
    torch.set_num_threads(2);cv2.setNumThreads(1)
    hi=load_edge();lo=Edge();lo.load_state_dict(torch.load(ROOT/'models/edge_low.pt',map_location='cpu',weights_only=True));lo.eval()
    net=load('v2');rows=[]
    def one(group,key,page,m):
        pred=dict(rule=mask(page,None),v2=mask(page,net),low=lo.predict(page,(128,180)),raw=hi.predict(page,edge=False),high=hi.predict(page))
        for name,p in pred.items():
            truth=m>0;q=p>0
            rows.append(dict(group=group,key=key,model=name,iou=float((q&truth).sum()/max(1,(q|truth).sum())),area=float(q.mean()),false_area=float((q&~truth).mean()),recall=float((q&truth).sum()/max(1,truth.sum()))))
            if group=='photo' and name=='high':
                im=page.copy();im[q]=.45*im[q]+.55*np.array([20,80,255]);cv2.imwrite(str(out/f'{key}_v3.png'),im)
    with ZipFile(path) as archive:
        for entry in json.loads((ROOT/'real_annotations_v2.json').read_text())['samples']:
            _,im,m=read_sample(archive,entry);one('photo' if m.any() else 'negative',entry['id'],im,m)
    def save():
        with (out/'edge.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
        summary={}
        for group in sorted({r['group'] for r in rows}):
            summary[group]={}
            for name in ('rule','v2','low','raw','high'):
                a=[r for r in rows if r['model']==name and r['group']==group]
                v={k:float(np.mean([r[k] for r in a])) for k in ['iou','area','false_area','recall']}
                v.update(n=len(a),nonempty=sum(r['area']>0 for r in a),median=float(np.median([r['iou'] for r in a])))
                summary[group][name]=v
                print(group,name,*(round(v[k],4) for k in ['iou','area','recall','median','nonempty']),flush=True)
        (out/'edge.json').write_text(json.dumps(summary,indent=2))
    save()
    docs=papers('test')
    for i,path in enumerate(pool('test')):
        side=i%4;key=docs[(i//4+6*side)%len(docs)]
        im,m=add(paper(key),path,side,np.random.default_rng(44000+i));one('OSR',44000+i,im,m)
    save()
if __name__=='__main__':evaluate(sys.argv[1])
