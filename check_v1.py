"""Reproduce the V1 direction and paired background checks after prepare_v2.py."""
from eval_v2 import *
def audit():
    cv2.setNumThreads(1);torch.set_num_threads(2)
    hold=sorted((ROOT/'data/fingertips').glob('*.png'))[67:]
    assert len(hold)==67
    net=load();directions=[];background=[]
    for s in range(620,680):
        base=clean_page(s)[0]
        for turn in (0,1):
            x,m,_=corrupt(np.rot90(base,turn).copy(),s,hold[s%67],False)
            x,m=np.rot90(x,-turn).copy(),np.rot90(m,-turn).copy()>0
            side=('left' if np.where(m)[1].mean()<234 else 'right') if not turn else ('top' if np.where(m)[0].mean()<331 else 'bottom')
            directions.append(dict(seed=s,side=side,iou=score(mask(x,net),m),ink=int((m&(base.max(2)<130)).sum())))
    for i,key in enumerate(papers('test')):
        s=620+i
        for name,b in [('template',clean_page(s)[0]),('OSR',paper(key))]:
            x,m,_=corrupt(b,s,hold[s%67],False)
            background.append(dict(source=name,doc=key.split('_')[0],id=key,seed=s,finger=hold[s%67].stem,
                                   clean_positive_fraction=(mask(b,net)>0).mean(),network=score(mask(x,net),m),rule=score(mask(x,None),m)))
    write('v1_directions',directions);write('v1_background',background)
if __name__=='__main__':audit()
