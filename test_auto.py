import cv2 as cv
import numpy as np
from auto_v5 import paper
from demo_v6 import networks,detect
from context_v5 import gaps

def test_v5_unmarked_document():
    im=np.full((352,512,3),225,np.uint8)
    cv.putText(im,'A clean page',(24,200),cv.FONT_HERSHEY_SIMPLEX,1,(22,22,22),2)
    m=detect(im,networks())
    assert not m.any()
    assert np.array_equal(im,paper(im,m)[0])
    assert gaps(im,m)[1]==[]

def test_paper_locality():
    im=np.full((352,512,3),220,np.uint8)
    m=np.zeros(im.shape[:2],np.uint8)
    cv.ellipse(m,(270,345),(40,70),0,0,360,255,-1)
    im[m>0]=(80,100,180)
    visual,area=paper(im,m)
    assert np.array_equal(visual[area==0],im[area==0])
    assert np.abs(visual[m>0].astype(float)-220).mean()<5

def test_context_no_readable_text():
    m=np.zeros((400,300),np.uint8);m[300:,100:170]=255
    assert not gaps(np.full((400,300,3),230,np.uint8),m)[1]

def test_synthetic_finger_inputs():
    from demo_v6 import ROOT
    for name,side in [('page','left'),('overlap','right')]:
        original=cv.imread(str(ROOT/'examples'/(name+'.png')))
        before=original.copy()
        m=detect(original,networks())
        result,area=paper(original,m)
        assert np.array_equal(original,before)
        assert np.array_equal(result[area==0],original[area==0])
        difference=np.max(cv.absdiff(result,original),axis=2)>35
        assert difference.sum()>2500
        x=np.where(difference)[1].mean()
        assert x<original.shape[1]*.25 if side=='left' else x>original.shape[1]*.75
