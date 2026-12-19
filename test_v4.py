import csv
import demo_v4 as app
import repair_v4 as repair
from ablate_v4 import metrics
from finger import ROOT,cv2,np,torch

def test_route():
    torch.set_num_threads(2)
    app.models=app.candidates()
    a,b=[cv2.imread(str(ROOT/'examples'/f)) for f in ('page.png','reference.png')]
    assert app.infer(a,version='auto4')['meta']['model']=='partial'
    paired=app.infer(a,b,version='auto4')['meta']
    assert paired['model']=='v3' and paired['used']>0
    assert 'replay' in app.models

def test_preview():
    im=np.random.default_rng(41).integers(0,256,(128,128,3),dtype=np.uint8)
    m=np.zeros(im.shape[:2],np.uint8)
    assert np.array_equal(im,repair.preview(im,m))
    assert all(x==0 for x in metrics(m,m).values())
    if repair.WEIGHT.exists():
        m[50:70,60:80]=255
        out=repair.preview(im,m)
        assert np.array_equal(im[m==0],out[m==0])

def test_sampling():
    keys=app.held_out()
    if (app.EXTRA/'manifest.csv').exists():
        with (app.EXTRA/'manifest.csv').open(encoding='utf-8-sig') as f:
            rows=list(csv.DictReader(f))
        assert len(set(keys))==30
        assert set(keys)=={r['key'] for r in rows if 36<=int(r['group'])<=50}
    else:
        assert keys==[]
