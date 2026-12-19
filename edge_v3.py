"""Frozen ImageNet MobileNetV3-Small features and a skip decoder."""
from finger import torch,nn,F,np,cv2,ROOT
from torchvision.models import mobilenet_v3_small,MobileNet_V3_Small_Weights
class Edge(nn.Module):
    def __init__(self,pretrained=False):
        super().__init__()
        enc=mobilenet_v3_small()
        if pretrained:
            file=ROOT.parent/'smartscan/data/downloads/mobilenet.pth'
            enc.load_state_dict(torch.load(file,map_location='cpu',weights_only=True) if file.exists() else MobileNet_V3_Small_Weights.DEFAULT.get_state_dict(progress=True))
        self.enc=enc.features[:9].eval().requires_grad_(False)
        self.head=nn.Sequential(nn.Conv2d(16+24+48+3,32,1,bias=False),nn.BatchNorm2d(32),nn.ReLU(),
            nn.Conv2d(32,16,3,padding=1,bias=False),nn.BatchNorm2d(16),nn.ReLU(),nn.Conv2d(16,1,1))
    def features(self,x):
        a=[F.avg_pool2d(x,4)]
        for i,m in enumerate(self.enc):
            x=m(x)
            if i in (1,3,8):a.append(F.interpolate(x,a[0].shape[-2:],mode='bilinear',align_corners=False))
        return torch.cat(a,1)
    @torch.inference_mode()
    def predict(self,page,size=(256,352),edge=True):
        z=self.head(self.features(input_tensor(page,size)[None])).sigmoid()[0,0].numpy()
        m=np.uint8(cv2.resize(z,page.shape[1::-1])>=.5)*255
        if not edge:return m
        _,lab,stats,_=cv2.connectedComponentsWithStats(m)
        h,w=m.shape; x,y,a,b,n=stats.T
        ok=(np.minimum.reduce([x/w,y/h,(w-x-a)/w,(h-y-b)/h])<=.012)&(n>=.00015*w*h)&(n<=.09*w*h)
        ok[0]=False
        return np.uint8(ok[lab])*255
def input_tensor(page,size):
    rgb=cv2.resize(page,size,interpolation=cv2.INTER_AREA)[:,:,::-1].copy()
    return (torch.from_numpy(rgb).float()/255-torch.tensor([.485,.456,.406])).div(torch.tensor([.229,.224,.225])).permute(2,0,1)
def load_edge():
    net=Edge()
    net.load_state_dict(torch.load(ROOT/'models/edge_v3.pt',map_location='cpu',weights_only=True))
    return net.eval()
