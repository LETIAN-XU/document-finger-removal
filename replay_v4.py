"""Exploratory rehearsal: train on MIDV plus synthetic examples, never on test IDs."""
from ablate_v4 import *
from train_edge import examples
from itertools import islice
def train():
    torch.manual_seed(41);cv2.setNumThreads(1);torch.set_num_threads(3)
    net=load_edge();head=net.head.eval();opt=torch.optim.AdamW(head.parameters(),lr=.0005)
    x=[];y=[]
    def append(a,b):
        x.append(input_tensor(a,(256,352)));y.append(cv2.resize(b,(64,88),interpolation=cv2.INTER_AREA))
    for r,im,m in corpus():
        if r['split']=='train':
            for j in range(4):append(np.rot90(im,j),np.rot90(m,j))
    assert len(x)==272
    for im,m in islice(examples('train'),544):append(im,m)
    x=torch.cat([net.features(batch) for batch in torch.stack(x).split(8)])
    y=torch.from_numpy(np.stack(y)).float()[:,None]/255
    for epoch in range(5):
        for ix in torch.randperm(len(x)).split(8):
            z=head(x[ix]);t=y[ix];p=z.sigmoid()
            loss=F.binary_cross_entropy_with_logits(z,t)+1-(2*(p*t).sum()+1)/(p.sum()+t.sum()+1)
            opt.zero_grad();loss.backward();opt.step()
        print(epoch+1,loss.item(),flush=True)
    torch.save(net.state_dict(),R/'replay.pt')
if __name__=='__main__':train()
