"""Run the local UI on loopback. All inference is performed on the host CPU."""
import argparse,base64,json,platform,time,hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import cv2,numpy as np,torch
from finger import load,recover,ROOT
from scan import locate,rectify
from networks import load_models

def encode(a):
    return 'data:image/png;base64,'+base64.b64encode(cv2.imencode('.png',a)[1]).decode()
def decode(value):
    im=cv2.imdecode(np.frombuffer(base64.b64decode(value.split(',')[1]),np.uint8),cv2.IMREAD_COLOR)
    if im is None or min(im.shape[:2])<60 or im.shape[0]*im.shape[1]>16000000:raise ValueError('Invalid image')
    return im

def infer(page,ref=None,auto=False):
    start=time.perf_counter()
    if auto:
        def scan(im):return rectify(im,locate(im,corner)[0])
        page=scan(page)
        if ref is not None:ref=scan(ref)
    res=recover(page,net,ref)
    res['page']=page
    if ref is not None:res['ref']=ref
    meta=dict(seconds=round(time.perf_counter()-start,3),device=platform.system()+' / CPU',
              id=hashlib.sha256(page.tobytes()).hexdigest()[:10],
              **{k:int(np.count_nonzero(res[k])) for k in ['mask','used','unresolved','margin']})
    print(json.dumps(meta),flush=True)
    return {'meta':meta,'images':{k:encode(v) for k,v in res.items()}}

class Handler(BaseHTTPRequestHandler):
    def send(self,content,mime):
        self.send_response(200);self.send_header('Content-Type',mime);self.send_header('Content-Length',str(len(content)))
        self.send_header('Cache-Control','no-store');self.end_headers();self.wfile.write(content)
    def do_GET(self):
        if self.path=='/':return self.send((ROOT/'index.html').read_bytes(),'text/html; charset=utf-8')
        if self.path in ['/examples/'+p for p in ('page.png','reference.png','overlap.png','overlap_ref.png')]:
            return self.send((ROOT/self.path[1:]).read_bytes(),'image/png')
        self.send_error(404)
    def do_POST(self):
        if self.path!='/infer' or self.headers.get('Content-Type')!='application/json':return self.send_error(400)
        try:
            n=int(self.headers['Content-Length'])
            if not 0<n<=32000000:raise ValueError()
            data=json.loads(self.rfile.read(n))
            value=infer(decode(data['page']),decode(data['ref']) if data.get('ref') else None,data.get('auto'))
            self.send(json.dumps(value).encode(),'application/json')
        except (ValueError,KeyError,TypeError,IndexError,cv2.error):self.send_error(400)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--port',type=int,default=8765)
    args=parser.parse_args()
    cv2.setNumThreads(1);torch.set_num_threads(2)
    net=load();corner,_=load_models()
    print(f'http://127.0.0.1:{args.port}  FingerNet / CPU',flush=True)
    HTTPServer(('127.0.0.1',args.port),Handler).serve_forever()
