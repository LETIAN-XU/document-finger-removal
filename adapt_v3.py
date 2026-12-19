"""Exploratory grouped out-of-fold adaptation. No fold checkpoint is deployed."""
from eval_edge import *
from edge_v3 import input_tensor
def run(path):
    torch.set_num_threads(3);cv2.setNumThreads(1)
    samples=json.loads((ROOT/'real_annotations_v2.json').read_text())['samples']
    groups=sorted({e['group'] for e in samples});assert len(groups)==18
    fold=[groups.index(e['group'])%6 for e in samples]
    with ZipFile(path) as archive:
        pages=[read_sample(archive,e)[1:] for e in samples]
    net=load_edge();xs=[];ys=[]
    for im,m in pages:
        for k in range(4):
            a=np.rot90(im,k);b=np.rot90(m,k)
            xs.append(input_tensor(a,(256,352)));ys.append(cv2.resize(b,(64,88),interpolation=cv2.INTER_AREA))
    x=torch.cat([net.features(batch) for batch in torch.stack(xs).split(8)])
    y=torch.from_numpy(np.stack(ys)).float()[:,None]/255
    rows=[]
    for seed in (41,42,43):
        for j in range(6):
            torch.manual_seed(seed);net=load_edge();head=net.head.eval()
            train=torch.tensor([i for i in range(len(x)) if fold[i//4]!=j])
            opt=torch.optim.AdamW(head.parameters(),lr=.001)
            for epoch in range(5):
                for ix in train[torch.randperm(len(train))].split(8):
                    z=head(x[ix]);t=y[ix];p=z.sigmoid()
                    loss=F.binary_cross_entropy_with_logits(z,t)+1-(2*(p*t).sum()+1)/(p.sum()+t.sum()+1)
                    opt.zero_grad();loss.backward();opt.step()
            for i,(im,m) in enumerate(pages):
                if fold[i]!=j:continue
                a=net.predict(im)>0;b=m>0
                rows.append(dict(seed=seed,fold=j,id=samples[i]['id'],positive=int(b.any()),iou=float((a&b).sum()/max((a|b).sum(),1)),area=float(a.mean()),recall=float((a&b).sum()/max(1,b.sum()))))
        r=[a for a in rows if a['seed']==seed]
        print(seed,np.mean([a['iou'] for a in r if a['positive']]),np.mean([a['area'] for a in r if not a['positive']]),flush=True)
    with (out/'grouped.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
if __name__=='__main__':run(sys.argv[1])
