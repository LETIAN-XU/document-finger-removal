"""Train on source IDs 0..50 and select with IDs 51..66 only."""
from finger import *
from fixtures import clean_page,corrupt
import json
def build(paths,seeds,augment):
    rng=np.random.default_rng(41)
    xs=[];ys=[]
    for i,s in enumerate(seeds):
        page,_=clean_page(s)
        im,y,_=corrupt(page,s,paths[i%len(paths)])
        if augment:
            if i%10==0: im=page;y[:]=0
            im=np.clip(im*rng.uniform(.76,1.06)+rng.normal(0,5,(1,1,3)),0,255).astype('uint8')
            if rng.random()<.5:im,y=cv2.flip(im,0),cv2.flip(y,0)
        xs.append(tensor(im))
        ys.append(torch.from_numpy(cv2.resize(y,SIZE,interpolation=cv2.INTER_AREA)).float()/255)
    return torch.stack(xs),torch.stack(ys)[:,None]
def train():
    torch.manual_seed(41);torch.set_num_threads(4);cv2.setNumThreads(1)
    files=sorted((ROOT/'data/fingertips').glob('*.png'))
    assert len(files)==134
    x,y=build(files[:51],range(1000,1306),True)
    vx,vy=build(files[51:67],range(30,46),False)
    net=FingerNet().to(memory_format=torch.channels_last)
    print('parameters',sum(p.numel() for p in net.parameters()),flush=True)
    opt=torch.optim.AdamW(net.parameters(),lr=.003)
    history=[];best=-1
    for epoch in range(1,17):
        net.train()
        losses=[]
        for idx in torch.randperm(len(y)).split(12):
            z=net(x[idx]); target=y[idx];prob=z.sigmoid()
            dice=1-(2*(prob*target).sum()+1)/(prob.sum()+target.sum()+1)
            loss=F.binary_cross_entropy_with_logits(z,target)+dice
            opt.zero_grad();loss.backward();opt.step();losses.append(loss.item())
        with torch.no_grad():
            net.eval()
            a=net(vx)>0;b=vy>.5
            val=((a&b).sum((1,2,3))/(a|b).sum((1,2,3))).mean().item()
        history.append(dict(epoch=epoch,loss=float(np.mean(losses)),val_iou=val))
        print(history[-1],flush=True)
        if val>best:
            torch.save(net.state_dict(),ROOT/'models/finger.pt');best=val
        (ROOT/'results/history.json').write_text(json.dumps(history,indent=2))
if __name__=='__main__':train()
