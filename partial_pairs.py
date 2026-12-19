from evaluate_v4 import case,metrics as quality,read,recover,torch,cv2,np,distance,write
from demo_v4 import candidates
from ablate_v4 import metrics as segmentation_metrics
def run_partial(which='partial'):
    net=candidates()[which];torch.set_num_threads(3);cv2.setNumThreads(1);rows=[]
    for i in range(120):
        a,b,base,m,roi,text=case(i);r=recover(a,net,b,check=True)
        ocr=read(r['scan'][roi])
        rows.append(dict(seed=55000+i,truth=text,ocr=ocr,exact=int(ocr==text),edits=distance(text,ocr),**segmentation_metrics(r['mask'],m),**quality(r['scan'],base,a,m)))
    write(which+'_pairs.csv',rows)
    print(sum(x['exact'] for x in rows),np.mean([x['iou'] for x in rows]))
if __name__=='__main__':
    import sys
    run_partial(sys.argv[1] if len(sys.argv)>1 else 'partial')
