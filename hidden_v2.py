"""Counterfactual: only change one fully hidden digit. Match with the unchanged reference."""
from eval_v2 import *
def run():
    net=load('v2');hands=pool('test');rows=[]
    for i in range(120):
        seed=55000+i;rng=np.random.default_rng(seed);side=i%4
        cx,cy=[(65,331),(234,46),(403,331),(234,616)][side]
        roi=np.s_[cy-23:cy+23,cx-59:cx+59]
        text=str(rng.integers(1000,10000));base=clean_page(seed)[0];base[roi]=base[0,0]
        def printcode(t):
            a=base.copy()
            cv2.putText(a,t,(cx-40,cy+11),cv2.FONT_HERSHEY_SIMPLEX,1,(30,30,30),2,cv2.LINE_AA)
            return a
        clean=printcode(text)
        page,m=add(clean,hands[i],side,rng,331 if side%2==0 else 234,125)
        state=rng.bit_generator.state
        for j in range(4):
            alt=text[:j]+str((int(text[j])+1)%10)+text[j+1:]
            wrong=printcode(alt)
            change=np.any(clean!=wrong,2)
            rng.bit_generator.state=state
            page2,_=add(wrong,hands[i],side,rng,331 if side%2==0 else 234,125)
            if not np.array_equal(page,page2) or not change.any():continue
            rng.bit_generator.state=state
            ref,_=add(wrong,hands[i+120],(side+2)%4,rng)
            angle=rng.uniform(-2,2)
            ref=cv2.warpAffine(ref,cv2.getRotationMatrix2D((234,331),angle,1.005),(468,662),borderMode=cv2.BORDER_REFLECT)
            out=recover(page,net,ref,check=True)
            row=dict(seed=seed,code=text,wrong=alt,changed=int(change.sum()),copied=int(((out['used']>0)&change).sum()),ocr=read(out['scan'][roi]))
            if not rows:
                for k,v in dict(original=clean,page=page,wrong=ref,output=out['scan']).items():
                    cv2.imwrite(str(OUT/('hidden_'+k+'.png')),v[roi])
            rows.append(row);break
    write('hidden',rows)
    print(len(rows),sum(r['copied']>0 for r in rows),sum(r['ocr']==r['wrong'] for r in rows))
if __name__=='__main__':
    torch.set_num_threads(2);cv2.setNumThreads(1);run()
