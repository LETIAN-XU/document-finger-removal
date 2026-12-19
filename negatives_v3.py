"""Extra visually screened no-finger pages. Requires local supplement manifest."""
from eval_edge import *
def run(path):
    torch.set_num_threads(2);cv2.setNumThreads(1)
    hi=load_edge();net=load('v2');rows=[]
    with ZipFile(path) as archive:
        for key in json.loads((ROOT/'data/negative_v3.json').read_text()):
            _,im,_=read_sample(archive,dict(image=key,status='negative',polygons=[]))
            preds=dict(rule=mask(im,None),v2=mask(im,net),raw=hi.predict(im,edge=False),high=hi.predict(im))
            rows.append(dict(image=key,**{k:float((a>0).mean()) for k,a in preds.items()}))
    with (out/'negative_extra.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    for k in preds:print(k,len(rows),sum(r[k]>0 for r in rows),np.mean([r[k] for r in rows]))
if __name__=='__main__':run(sys.argv[1])
