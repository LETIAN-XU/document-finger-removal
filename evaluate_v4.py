"""End-to-end comparison on fixed known pages. Foreground SSIM uses an 11x11 Gaussian window."""
from pairs_v3 import roi_at,distance,read,add,pool,clean_page,recover,cv2,np,torch,ThreadPoolExecutor
from ablate_v4 import R,write,load_edge
from repair_v4 import preview
import time,json
def case(i):
    hands=pool('test');seed=55000+i;rng=np.random.default_rng(seed);base=clean_page(seed)[0];s=i%4
    x,y,roi=roi_at(s);text=str(rng.integers(1000,10000));base[roi]=base[0,0]
    cv2.putText(base,text,(x-40,y+11),cv2.FONT_HERSHEY_SIMPLEX,1,(30,30,30),2,cv2.LINE_AA)
    a,m=add(base,hands[i],s,rng,331 if s%2==0 else 234,125)
    b,_=add(base,hands[i+120],(s+2)%4,rng)
    b=cv2.warpAffine(b,cv2.getRotationMatrix2D((234,331),rng.uniform(-2,2),1.005),(468,662),borderMode=cv2.BORDER_REFLECT)
    return a,b,base,m,roi,text
def gray(a):return cv2.cvtColor(a,cv2.COLOR_BGR2GRAY).astype('float32')
def ssim(x,y,hit):
    def g(a):return cv2.GaussianBlur(a,(11,11),1.5)
    a,b=g(x),g(y);c1=2.55**2;c2=7.65**2
    score=((2*a*b+c1)*(2*(g(x*y)-a*b)+c2))/((a*a+b*b+c1)*(g(x*x)-a*a+g(y*y)-b*b+c2))
    return float(score[hit].mean())
def metrics(out,base,page,m):
    hit=m>0;x=gray(base);y=gray(out);a=gray(page);ink=(x<130)&(a<130)&~hit
    err=(out.astype('float32')-base)[hit]
    return dict(mae=float(np.abs(err).mean()),psnr=float(10*np.log10(255**2/max(1e-8,np.mean(err*err)))),ssim=ssim(x,y,hit),lost=float((y[ink]>=170).mean()))
def run():
    torch.set_num_threads(3);cv2.setNumThreads(1);net=load_edge();rows=[]
    with ThreadPoolExecutor(4) as ex:
        for i in range(120):
            a,b,base,m,roi,text=case(i)
            r=recover(a,net,b,check=True);region=cv2.dilate(r['mask'],np.ones((5,5),np.uint8))
            start=time.perf_counter();deep=preview(a,region);ms=1000*(time.perf_counter()-start)
            ims=dict(input=a,telea=r['preview'],ns=cv2.inpaint(a,region,3,cv2.INPAINT_NS),lama=deep,safe=r['scan'],single=recover(a,net)['scan'])
            for k,val in zip(ims,ex.map(read,[im[roi] for im in ims.values()])):
                rows.append(dict(seed=55000+i,method=k,truth=text,ocr=val,exact=int(val==text),edits=distance(text,val),lama_ms=ms if k=='lama' else '',**metrics(ims[k],base,a,m)))
            if i<8:
                for k,im in dict(**ims,base=base,ref=b).items():cv2.imwrite(str(R/f'{55000+i}_{k}.png'),im)
            if i%10==0:write('repair.csv',rows);print(i,ms,flush=True)
    write('repair.csv',rows);s=[]
    for k in ims:
        t=[r for r in rows if r['method']==k]
        s.append(dict(method=k,exact=sum(r['exact'] for r in t),cer=sum(r['edits'] for r in t)/480,**{a:np.mean([r[a] for r in t]) for a in ('mae','psnr','ssim','lost')}))
    write('repair_summary.csv',s)
if __name__=='__main__':run()
