from edge_v3 import load_edge,ROOT,cv2,torch,np
from finger import recover
from pairs_v3 import distance

def test_v3_prediction():
    torch.set_num_threads(2)
    net=load_edge()
    im=cv2.imread(str(ROOT/'examples/page.png'))
    raw=net.predict(im,edge=False)
    result=recover(im,net)
    assert result['mask'].shape==im.shape[:2]
    assert np.all(result['mask']<=raw) and result['mask'].any()
    assert not result['used'].any()
    assert set(np.unique(result['mask']))=={0,255}
    assert all(not p.requires_grad for p in net.enc.parameters())

def test_cer():
    assert distance('4321','4321')==0
    assert distance('4321','')==4
    assert distance('4321','431')==1
    assert distance('4321','43210')==1
    assert distance('4321','4322')==1
