"""Train both variants on the same placements. Only training backgrounds differ."""
import csv,json,sys
from functools import lru_cache
from pathlib import Path
from finger import ROOT,SIZE,FingerNet,tensor,torch,cv2,np,F
from fixtures import clean_page
D=ROOT/'v2data'
OUT=ROOT/'results/v2'
OUT.mkdir(exist_ok=True,parents=True)
def pool(split):
    with open(ROOT/'data/hand_v2.csv') as f:
        return [D/'data/fingertips'/(r['id']+'.png') for r in csv.DictReader(f) if r['split']==split]
def papers(split):
    with open(ROOT/'data/osr_split.csv') as f:
        return [r['id'] for r in csv.DictReader(f) if r['split']==split]
@lru_cache(280)
def paper(key):
    return cv2.resize(cv2.imread(str(D/'osr'/(key+'.jpg'))),(468,662),interpolation=cv2.INTER_AREA)
def add(page,path,side,rng,center=None,size=None):
    img=np.rot90(page,side).copy()
    h,w=img.shape[:2]
    m=np.zeros((h,w),np.uint8)
    tip=cv2.imread(str(path),-1)
    a=size or int(rng.integers(58,150));b=int(a*rng.uniform(.46,.84))
    patch=cv2.resize(tip,(a,b))
    y=int(np.clip((center if center is not None else rng.integers(0,h))-b//2,0,h-b))
    alpha=patch[:,:,3:4].astype('float32')/255
    roi=img[y:y+b,:a]
    roi[:]=np.uint8(roi*(1-alpha)+patch[:,:,:3]*alpha)
    m[y:y+b,:a]=255*(alpha[:,:,0]>.5)
    return np.rot90(img,-side).copy(),np.rot90(m,-side).copy()
def build(split,control=False):
    paths=pool(split);bg=papers(split);xs=[];ys=[]
    training=split=='train'
    count=2400 if training else 240
    for i in range(count):
        seed=(23000 if training else 33000)+i
        rng=np.random.default_rng(seed)
        use_real=(i%8 in (0,2,5,7)) and not control
        im=paper(bg[(i//8*4 + [0,2,5,7].index(i%8))%len(bg)]).copy() if use_real else clean_page(seed)[0]
        if training and i%6==5:
            label=np.zeros(im.shape[:2],np.uint8)
        else:
            j=i-i//6 if training else i
            im,label=add(im,paths[j%len(paths)],j%4,rng)
            if training and j%5==0:
                im,m=add(im,paths[(j+73)%len(paths)],(j//5+1)%4,rng)
                label|=m
        if training:
            im=cv2.resize(im,SIZE,interpolation=cv2.INTER_AREA)
            im=np.uint8(np.clip(im*rng.uniform(.70,1.09)+rng.normal(0,6,(1,1,3)),0,255))
            if rng.random()<.33:im=cv2.GaussianBlur(im,(3,3),.65)
        xs.append(tensor(im))
        ys.append(torch.from_numpy(cv2.resize(label,SIZE,interpolation=cv2.INTER_AREA)).float()/255)
    return torch.stack(xs),torch.stack(ys)[:,None]
def train(control=False):
    name='template' if control else 'v2'
    torch.manual_seed(41);torch.set_num_threads(4);cv2.setNumThreads(1)
    x,y=build('train',control);vx,vy=build('val')
    print(name,x.shape,vx.shape,flush=True)
    net=FingerNet().to(memory_format=torch.channels_last)
    opt=torch.optim.AdamW(net.parameters(),lr=.003)
    hist=[];best=-1
    for epoch in range(1,11):
        net.train();losses=[]
        for idx in torch.randperm(len(y)).split(16):
            z=net(x[idx]);target=y[idx];prob=z.sigmoid()
            dice=1-(2*(prob*target).sum()+1)/(prob.sum()+target.sum()+1)
            loss=F.binary_cross_entropy_with_logits(z,target)+dice
            opt.zero_grad();loss.backward();opt.step();losses.append(loss.item())
        with torch.inference_mode():
            net.eval()
            a=torch.cat([net(xb)>0 for xb in vx.split(16)]);b=vy>.5
            val=((a&b).sum((1,2,3))/(a|b).sum((1,2,3))).mean().item()
        hist.append(dict(epoch=epoch,loss=float(np.mean(losses)),val_iou=val))
        print(name,hist[-1],flush=True)
        if val>best:
            torch.save(net.state_dict(),ROOT/('models/finger_'+name+'.pt'));best=val
        (OUT/(name+'_history.json')).write_text(json.dumps(hist,indent=2))
if __name__=='__main__':train('--template' in sys.argv)
