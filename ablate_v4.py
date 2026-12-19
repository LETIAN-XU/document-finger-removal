"""Fixed-budget, document-grouped MIDV ablations. Run with the local supplement."""
from edge_v3 import *
from finger import block
from pathlib import Path
import csv,json,time
R=ROOT/'results/v4';R.mkdir(exist_ok=True,parents=True)
D=ROOT.parent/'实拍扩充'
def corpus():
    for r in csv.DictReader((D/'manifest.csv').open(encoding='utf-8-sig')):
        if r['label']=='uncertain':continue
        name=r['key']+'.png'
        yield r,cv2.imread(str(D/'rect'/name)),cv2.imread(str(D/'masks'/name),0)
def metrics(a,b):
    a=a>0;b=b>0
    inter=(a&b).sum()
    def border(x):
        u=x.astype('uint8');return u-cv2.erode(u,np.ones((3,3),np.uint8))
    def hit(x,y):
        return (x&cv2.dilate(y,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5)))).sum()/max(1,x.sum())
    u,v=border(a),border(b);p,q=hit(u,v),hit(v,u)
    return dict(iou=inter/max(1,(a|b).sum()),precision=inter/max(1,a.sum()),recall=inter/max(1,b.sum()),dice=2*inter/max(1,a.sum()+b.sum()),bf=2*p*q/max(1e-10,p+q),area=a.mean())
class SmallUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.down=nn.ModuleList([block(a,b) for a,b in [(3,8),(8,16),(16,32),(32,64),(64,128)]])
        self.up=nn.ModuleList([block(c*3,c) for c in (64,32,16,8)])
        self.out=nn.Conv2d(8,1,1)
    def forward(self,x):
        stack=[]
        for i,m in enumerate(self.down):
            x=m(F.max_pool2d(x,2) if i else x);stack.append(x)
        for m,s in zip(self.up,stack[-2::-1]):
            x=m(torch.cat([F.interpolate(x,s.shape[-2:],mode='bilinear',align_corners=False),s],1))
        return F.avg_pool2d(self.out(x),4)
def filt(m):
    _,lab,stats,_=cv2.connectedComponentsWithStats(m)
    h,w=m.shape;x,y,a,b,n=stats.T
    ok=(np.minimum.reduce([x/w,y/h,(w-x-a)/w,(h-y-b)/h])<=.012)&(n>=.00015*w*h)&(n<=.09*w*h)
    ok[0]=False
    return np.uint8(ok[lab])*255
def forward(net,x,kind):
    if kind=='unet':return net(x)
    z=net.features(x)
    if kind=='deep':z=torch.cat([z[:,:3],torch.zeros_like(z[:,3:43]),z[:,43:]],1)
    return net.head(z)
def write(name,rows):
    with (R/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def run():
    torch.set_num_threads(3);cv2.setNumThreads(1);dev='mps' if torch.backends.mps.is_available() else 'cpu'
    x=[];y=[];test=[];rows=[];summ=[]
    for r,im,m in corpus():
        if r['split']=='test':test.append((r,im,m));continue
        for j in range(4):
            x.append(input_tensor(np.rot90(im,j),(256,352)))
            y.append(cv2.resize(np.rot90(m,j),(64,88),interpolation=cv2.INTER_AREA))
    assert len(x)==272 and len(test)==30
    x=torch.stack(x);y=torch.from_numpy(np.stack(y)).float()[:,None]/255
    for kind in ['multi','deep','random','partial','unet']:
        torch.manual_seed(41)
        net=(SmallUNet() if kind=='unet' else Edge(kind!='random')).to(dev)
        if kind=='partial':net.enc[7:].requires_grad_(True)
        opt=torch.optim.AdamW([p for p in net.parameters() if p.requires_grad],lr=.001)
        g=torch.Generator().manual_seed(41)
        for epoch in range(5):
            for ix in torch.randperm(len(x),generator=g).split(8):
                z=forward(net,x[ix].to(dev),kind);t=y[ix].to(dev);p=z.sigmoid()
                loss=F.binary_cross_entropy_with_logits(z,t)+1-(2*(p*t).sum()+1)/(p.sum()+t.sum()+1)
                opt.zero_grad();loss.backward();opt.step()
            print(dev,kind,epoch,float(loss.detach()),flush=True)
        net.cpu().eval();torch.save(net.state_dict(),R/(kind+'.pt'))
        with torch.inference_mode():
            for r,im,m in test:
                start=time.perf_counter()
                z=forward(net,input_tensor(im,(256,352))[None],kind).sigmoid()[0,0].numpy()
                a=np.uint8(cv2.resize(z,im.shape[1::-1])>=.5)*255
                raw_ms=(time.perf_counter()-start)*1000
                filtered=filt(a)
                filter_ms=(time.perf_counter()-start)*1000
                for k,pred,ms in [('raw',a,raw_ms),('filter',filtered,filter_ms)]:
                    rows.append(dict(model=kind,post=k,key=r['key'],positive=int(m.any()),ms=ms,**metrics(pred,m)))
        for post in ('raw','filter'):
            t=[r for r in rows if r['model']==kind and r['post']==post];p=[r for r in t if r['positive']]
            s=dict(model=kind,post=post,params=sum(a.numel() for a in net.parameters()),trained=sum(a.numel() for a in net.parameters() if a.requires_grad),false=sum(a['area']>0 for a in t if not a['positive']),ms=np.median([a['ms'] for a in t]),**{k:np.mean([a[k] for a in p]) for k in ('iou','precision','recall','dice','bf')})
            summ.append(s);print(s,flush=True)
        write('ablation.csv',rows);write('models.csv',summ)
if __name__=='__main__':run()
