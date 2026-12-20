from document_v6 import *
from words_v6 import recover_words
from demo_v6 import networks,detect,paper,ROOT
import shutil,pytest

def test_quad():
    photo=np.full((600,800,3),36,np.uint8)
    quad=np.array([[100,65],[667,50],[690,522],[85,530]],np.int32)
    cv.fillConvexPoly(photo,quad,(210,215,220))
    q=page_quad(photo)
    assert q is not None and np.max(np.abs(q-quad))<10
    assert page_quad(np.full_like(photo,230)) is None

def test_light_and_angle():
    page=np.full((600,820,3),225,np.uint8)
    for i in range(8):
        cv.putText(page,'Research on the printed page',(70,100+52*i),0,1,(10,10,10),2,cv.LINE_AA)
    page=np.uint8(page*np.linspace(.55,1,820)[None,:,None])
    clean,_=scan_document(page)
    assert clean[35,:,0].std()<page[35,:,0].std()*.3
    M=cv.getRotationMatrix2D((410,300),-12,1)
    rot=cv.warpAffine(page,M,(820,600),borderMode=cv.BORDER_REPLICATE)
    assert abs(angle_of_text(rot)-12)<1.5
    assert scan_document(rot)[0].shape[0]>=600

@pytest.mark.skipif(not shutil.which('tesseract'),reason='English OCR not installed')
def test_infer_matched_words():
    for name,expected in [('page',['Sample','Output']),('overlap',[])]:
        im=cv.imread(str(ROOT/f'examples/{name}.png'))
        vis,m=paper(im,detect(im,networks()))
        out,rows=recover_words(vis,m)
        assert [r['word'] for r in rows]==expected
        assert np.array_equal(vis[m==0],out[m==0])
