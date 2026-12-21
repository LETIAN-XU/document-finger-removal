import numpy as np
import context_v7 as c
from glyphs_v7 import match

def test_no_region():
    im=np.full((320,480,3),240,np.uint8)
    out,rows,_=c.context(im,np.zeros(im.shape[:2],np.uint8))
    assert not rows and np.array_equal(out,im)

def test_next_line_and_margin():
    a=np.zeros((420,820),np.uint8)
    lines=[('甲'*20,45,y,600,30) for y in [30,80,130,230,280]]
    lines.append(('乙'*17,45,180,510,30))
    a[174:216,555:700]=255
    result=c.tails(lines,a,np.eye(2,3))
    assert len(result)==1
    g=result[0][-1]
    assert g['n']==3 and g['right']=='甲'*20
    assert not c.tails(lines,np.zeros_like(a),np.eye(2,3))

def test_uniform_occlusion_is_not_glyph_evidence():
    gray=np.full((180,340),235,np.uint8)
    ma=np.zeros_like(gray);ma[65:110,120:200]=255
    g=dict(n=3,pitch=26,x=120,end=200,y=87,word='测试图')
    assert match(gray,gray,ma,g,[('原始测试图',0,4,130,25)]) is None

def test_no_unverified_name_written(monkeypatch):
    m=np.zeros((240,490),np.uint8);m[100:140,210:300]=255
    v=np.full((240,490,3),242,np.uint8)
    monkeypatch.setattr(c,'gaps',lambda *args:(np.eye(2,3),[dict(x=210,end=300,y=120,n=3,pitch=30,left='书中记载。',right='曾经说：“',prefix='')]))
    monkeypatch.setattr(c,'rows_for_page',lambda gray:[])
    monkeypatch.setattr(c,'attribution',lambda *args:('某某某','待核对'))
    monkeypatch.setattr(c,'fill',lambda *args: (_ for _ in ()).throw(AssertionError('should abstain')))
    out,rows,_=c.context(v,m)
    assert not rows[0]['paint'] and np.array_equal(out,v)

def test_three_regions_and_independent_ownership():
    from multi_v7 import split_regions,owner,parallel_hint
    m=np.zeros((640,480),np.uint8)
    for x,y in [(385,280),(250,520),(0,500)]:m[y:y+85,x:x+78]=255
    lab,groups=split_regions(m)
    assert len(groups)==3
    assert len({owner(lab,groups,np.eye(2,3),dict(x=x,end=x+55,y=y,pitch=20)) for x,y in [(390,320),(260,550),(5,530)]})==3
    assert parallel_hint('是一个例子；作为对象，是一')=='个对象'
    assert not parallel_hint('我们的目标是一')
