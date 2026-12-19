from train_v2 import *
from edge_v3 import Edge,input_tensor
out=ROOT/'results/v3';out.mkdir(exist_ok=True)
def examples(split):
    train=split=='train';hands=pool(split);bg=papers(split)
    for i in range(1600 if train else 240):
        seed=(70100 if train else 76100)+i;r=np.random.default_rng(seed)
        im=paper(bg[i%len(bg)]).copy() if i%3 else clean_page(seed)[0]
        if i%3==1:
            for j in range(7):
                x,y=r.integers([0,0],[460,660]);color=tuple(map(int,r.integers(35,245,3)))
                cv2.rectangle(im,(x,y),(x+int(r.integers(30,210)),y+int(r.integers(30,200))),color,-1)
        side=int(r.integers(4));size=int(r.integers(53,144))
        if i%7==6 and train:m=np.zeros(im.shape[:2],np.uint8)
        else:
            im,m=add(im,hands[i%len(hands)],side,r,size=size)
            if i%4!=0:
                k=int(size*r.uniform(.35,.79))
                for a in (im,m):
                    u=np.rot90(a,side);u[:,:-k]=u[:,k:].copy();u[:,-k:]=u[:,-k-1:-k]
        im=np.uint8(np.clip(im.astype('float32')*r.uniform(.67,1.12)+r.normal(0,9,(1,1,3)).astype('float32'),0,255))
        yield im,m
def cache(split,size):
    f=[];g=[];a=[];b=[]
    for im,m in examples(split):
        a.append(input_tensor(im,size));b.append(cv2.resize(m,(size[0]//4,size[1]//4),interpolation=cv2.INTER_AREA))
        if len(a)==16:
            f.append(model.features(torch.stack(a).to(dev)).half().cpu());g.append(torch.from_numpy(np.stack(b)).float()[:,None]/255);a=[];b=[]
    assert not a
    print(split,size,flush=True)
    return torch.cat(f),torch.cat(g)
if __name__=='__main__':
    torch.set_num_threads(3);cv2.setNumThreads(1);torch.manual_seed(41)
    dev='mps' if torch.backends.mps.is_available() else 'cpu'; print(dev,flush=True)
    for name,size in [('edge_v3',(256,352)),('edge_low',(128,180))]:
        torch.manual_seed(41);model=Edge(True).to(dev)
        x,y=cache('train',size);v,t=cache('val',size)
        head=model.head;opt=torch.optim.AdamW(head.parameters(),lr=.004);hist=[];best=-1
        for epoch in range(10):
            head.train()
            for ix in torch.randperm(len(x)).split(32):
                z=head(x[ix].to(dev,dtype=torch.float32));gt=y[ix].to(dev);p=z.sigmoid()
                loss=F.binary_cross_entropy_with_logits(z,gt)+1-(2*(p*gt).sum()+1)/(p.sum()+gt.sum()+1)
                opt.zero_grad();loss.backward();opt.step()
            head.eval()
            with torch.no_grad():
                a=torch.cat([(head(u.to(dev,dtype=torch.float32))>0).cpu() for u in v.split(32)]);b=t>.5
                score=float(((a&b).sum((1,2,3))/(a|b).sum((1,2,3)).clamp_min(1)).mean())
            hist.append(score);print(name,epoch+1,score,flush=True)
            if score>best:torch.save(model.state_dict(),ROOT/f'models/{name}.pt');best=score
            (out/f'{name}.json').write_text(json.dumps(hist))
        del x,y,v,t
