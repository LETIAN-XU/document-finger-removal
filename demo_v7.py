"""Automatic single-photo book-page demo, local only."""
import argparse,hashlib,json,time
from http.server import BaseHTTPRequestHandler,HTTPServer
from functools import lru_cache
import cv2 as cv,numpy as np,torch
from demo_v4 import candidates,decode,encode,ROOT
from auto_v5 import detect,paper
from context_v7 import context
from multi_v7 import split_regions,mark,preserve_ink
from words_v6 import recover_words
from document_v6 import page_quad,dewarp,scan_document

@lru_cache(1)
def networks():
    return {k:v for k,v in candidates().items() if k in ('v2','v3','partial')}

def infer(page):
    start=time.perf_counter()
    q=page_quad(page)
    if q is not None:page=dewarp(page,q)
    m=detect(page,networks())
    visual,area=paper(page,m)
    overlay=page.copy()
    sel=area>0
    overlay[sel]=np.uint8(.4*page[sel]+.6*np.array([35,129,248]))
    _,groups=split_regions(area)
    mark(overlay,groups)
    final=visual;rows=[];msg='未识别到可靠的页边手指，保留原图'
    if sel.any():
        try:final,rows,msg=context(visual,area,page)
        except Exception as e:
            print('Context stage unavailable:',type(e).__name__,flush=True)
            msg='文字识别或补全不可用，仅修复纸面'
        if not rows:
            try:
                final,rows=recover_words(visual,area)
                if rows:msg='蓝色为同页字形匹配结果，请核对原文'
            except Exception as e:
                print('English matching unavailable:',type(e).__name__,flush=True)
                msg='仅补纸面，英文匹配不可用'
    if len(groups)>1:
        kept=preserve_ink(page,visual,area,groups,rows)
        untouched=np.all(final==visual,axis=2)
        final=final.copy();final[untouched]=kept[untouched];visual=kept
        if rows and all('region' in r for r in rows):
            msg=f"检测到 {len(groups)} 处遮挡，定位到 {len(rows)} 个疑似文字缺口，{sum(r['paint'] for r in rows)} 个已标蓝。编号见处理范围。"
    scan,detail=scan_document(final,q)
    return dict(detail=detail,seconds=round(time.perf_counter()-start,2),pixels=int(sel.sum()),message=msg,rows=rows,groups=groups,
                images={k:encode(v) for k,v in dict(scan=scan,overlay=overlay,paper=visual,final=final,mask=m).items()})

class Handler(BaseHTTPRequestHandler):
    def reply(self,content,kind):
        self.send_response(200);self.send_header('Content-Type',kind);self.send_header('Content-Length',str(len(content)))
        self.send_header('Cache-Control','no-store');self.end_headers();self.wfile.write(content)
    def do_GET(self):
        if self.path=='/':return self.reply((ROOT/'v7.html').read_bytes(),'text/html; charset=utf-8')
        if self.path=='/health':return self.reply(b'book-v7','text/plain')
        if self.path=='/example-margin':return self.reply((ROOT/'examples/overlap.png').read_bytes(),'image/png')
        if self.path=='/example':return self.reply((ROOT/'examples/page.png').read_bytes(),'image/png')
        self.send_error(404)
    def do_POST(self):
        if self.path!='/infer' or self.headers.get('Content-Type')!='application/json':return self.send_error(400)
        try:
            n=int(self.headers['Content-Length'])
            if not 0<n<=32000000:raise ValueError()
            page=decode(json.loads(self.rfile.read(n))['page'])
            if max(page.shape[:2])>2400:
                s=2400/max(page.shape[:2]);page=cv.resize(page,None,fx=s,fy=s,interpolation=cv.INTER_AREA)
            result=infer(page)
            self.reply(json.dumps(result,ensure_ascii=False).encode(),'application/json')
        except (KeyError,TypeError,ValueError,cv.error,IndexError):self.send_error(400)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--port',type=int,default=8768)
    port=p.parse_args().port
    torch.set_num_threads(3);cv.setNumThreads(1);networks()
    print(f'http://127.0.0.1:{port}  V7 · CPU',flush=True)
    HTTPServer(('127.0.0.1',port),Handler).serve_forever()
