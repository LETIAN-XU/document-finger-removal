"""Run the local UI on loopback. All inference is performed on the host CPU."""
import argparse,base64,json,platform,time,hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import cv2,numpy as np,torch
from finger import load,recover,ROOT,mask
from scan import locate,rectify
from networks import load_models
import secrets,csv
from edge_v3 import load_edge
from repair_v4 import preview,WEIGHT
EXTRA=ROOT.parent/'实拍扩充'
def held_out():
    manifest=EXTRA/'manifest.csv'
    if not manifest.exists():return []
    with manifest.open(encoding='utf-8-sig') as f:
        return [r['key'] for r in csv.DictReader(f) if r['split']=='test' and r['key'].replace('_','').isalnum() and (EXTRA/'rect'/(r['key']+'.png')).is_file()]
def candidates():
    models={'v2':load('v2'),'v3':load_edge()}
    for name,path in [('midv',EXTRA/'midv41.pt'),('mixed',EXTRA/'mixed41.pt'),('replay',ROOT/'results/v4/replay.pt'),('partial',ROOT/'results/v4/partial.pt')]:
        if path.is_file():
            m=load_edge();m.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
            if name=='partial':
                from functools import partial
                m.predict=partial(m.predict,edge=False)
            models[name]=m
    return models

def encode(a):
    return 'data:image/png;base64,'+base64.b64encode(cv2.imencode('.png',a)[1]).decode()
def decode(value):
    im=cv2.imdecode(np.frombuffer(base64.b64decode(value.split(',')[1]),np.uint8),cv2.IMREAD_COLOR)
    if im is None or min(im.shape[:2])<60 or im.shape[0]*im.shape[1]>16000000:raise ValueError('Invalid image')
    return im

def manual_margin(page,point):
    # An explicit, separate operation. Do not treat user confirmation as ground truth.
    h,w=page.shape[:2]
    x,y=point
    if not (0<=x<1 and 0<=y<1):raise ValueError()
    m=mask(page,None)
    _,labels=cv2.connectedComponents(m)
    key=labels[int(y*h),int(x*w)]
    if not key:return None
    select=labels==key
    if select.mean()>.06:return None
    region=cv2.dilate(np.uint8(select)*255,np.ones((5,5),np.uint8))
    scan=cv2.inpaint(page,region,4,cv2.INPAINT_TELEA)
    scan[region==0]=page[region==0]
    return scan,region

def infer(page,ref=None,auto=False,point=None,version="v2",visual=False):
    start=time.perf_counter()
    if auto:
        def scan(im):return rectify(im,locate(im,corner)[0])
        page=scan(page)
        if ref is not None:ref=scan(ref)
    if version=='auto4':version='v3' if ref is not None else 'partial'
    if version not in models:raise ValueError()
    res=recover(page,models[version],ref,check=True)
    if visual and point is None:
        region=cv2.dilate(res['mask'],np.ones((5,5),np.uint8))
        res['ns']=cv2.inpaint(page,region,3,cv2.INPAINT_NS)
        if WEIGHT.is_file():res['lama']=preview(page,region)
    mode='auto'
    if point is not None and ref is None:
        corrected=manual_margin(page,point)
        if corrected is None:mode='miss'
        else:
            mode='manual'
            scan,area=corrected
            res['scan']=scan
            res['margin']=area
            res['unresolved']=cv2.bitwise_and(res['mask'],cv2.bitwise_not(area))
            res['overlay']=page.copy()
            res['overlay'][area>0]=np.uint8(.42*page[area>0]+.58*np.array([35,126,245]))
    res['page']=page
    if ref is not None:res['ref']=ref
    meta=dict(model=version,mode=mode,seconds=round(time.perf_counter()-start,3),device=platform.system()+' / CPU',
              id=hashlib.sha256(page.tobytes()).hexdigest()[:10],
              **{k:int(np.count_nonzero(res[k])) for k in ['mask','used','unresolved','margin']})
    print(json.dumps(meta),flush=True)
    return {'meta':meta,'images':{k:encode(v) for k,v in res.items()}}

class Handler(BaseHTTPRequestHandler):
    def send(self,content,mime):
        self.send_response(200);self.send_header('Content-Type',mime);self.send_header('Content-Length',str(len(content)))
        self.send_header('Cache-Control','no-store');self.end_headers();self.wfile.write(content)
    def do_GET(self):
        if self.path=='/options':
            return self.send(json.dumps(dict(models=list(models),count=len(samples),lama=WEIGHT.is_file())).encode(),'application/json')
        if self.path=='/random' and samples:
            key=secrets.choice(samples)
            return self.send(json.dumps(dict(key=key,image=encode(cv2.imread(str(EXTRA/'rect'/(key+'.png')))))).encode(),'application/json')
        if self.path=='/':return self.send((ROOT/'v4.html').read_bytes(),'text/html; charset=utf-8')
        if self.path in ['/examples/'+p for p in ('page.png','reference.png','overlap.png','overlap_ref.png')]:
            return self.send((ROOT/self.path[1:]).read_bytes(),'image/png')
        self.send_error(404)
    def do_POST(self):
        if self.path!='/infer' or self.headers.get('Content-Type')!='application/json':return self.send_error(400)
        try:
            n=int(self.headers['Content-Length'])
            if not 0<n<=32000000:raise ValueError()
            data=json.loads(self.rfile.read(n))
            value=infer(decode(data['page']),decode(data['ref']) if data.get('ref') else None,data.get('auto'),data.get('point'),data.get('model','v2'),data.get('visual',False))
            self.send(json.dumps(value).encode(),'application/json')
        except (ValueError,KeyError,TypeError,IndexError,cv2.error):self.send_error(400)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--port',type=int,default=8765)
    args=parser.parse_args()
    cv2.setNumThreads(1);torch.set_num_threads(2)
    models=candidates();samples=held_out();corner,_=load_models()
    print(f'http://127.0.0.1:{args.port}  CPU  {list(models)}  n={len(samples)}',flush=True)
    HTTPServer(('127.0.0.1',args.port),Handler).serve_forever()
