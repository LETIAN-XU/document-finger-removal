"""Same protocol, Apple Silicon training. Run both variants consecutively."""
from train_v2 import *
def run(control,vx,vy):
    name='template' if control else 'v2'
    torch.manual_seed(41)
    x,y=build('train',control)
    x=x.to('mps');y=y.to('mps')
    print(name,x.shape,vx.shape,flush=True)
    net=FingerNet().to('mps',memory_format=torch.channels_last)
    opt=torch.optim.AdamW(net.parameters(),lr=.003)
    hist=[];best=-1
    for epoch in range(1,11):
        net.train();losses=[]
        for idx in torch.randperm(len(y)).split(16):
            idx=idx.to('mps')
            z=net(x[idx]);target=y[idx];prob=z.sigmoid()
            dice=1-(2*(prob*target).sum()+1)/(prob.sum()+target.sum()+1)
            loss=F.binary_cross_entropy_with_logits(z,target)+dice
            opt.zero_grad();loss.backward();opt.step();losses.append(loss.detach())
        with torch.inference_mode():
            net.eval()
            a=torch.cat([net(xb)>0 for xb in vx.split(16)]).cpu();b=vy>.5
            val=((a&b).sum((1,2,3))/(a|b).sum((1,2,3))).mean().item()
        hist.append(dict(epoch=epoch,loss=torch.stack(losses).mean().item(),val_iou=val))
        print(name,hist[-1],flush=True)
        if val>best:
            torch.save({k:v.cpu() for k,v in net.state_dict().items()},ROOT/('models/finger_'+name+'.pt'));best=val
        (OUT/(name+'_history.json')).write_text(json.dumps(hist,indent=2))
if __name__=='__main__':
    torch.set_num_threads(2);cv2.setNumThreads(1)
    vx,vy=build('val');vx=vx.to('mps')
    for control in (False,True):run(control,vx,vy)
