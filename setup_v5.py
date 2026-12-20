"""Fetch a pinned Chinese masked language model for local context suggestions."""
from pathlib import Path
import hashlib,subprocess,sys,urllib.request,shutil
ROOT=Path(__file__).resolve().parent
BASE='https://huggingface.co/google-bert/bert-base-chinese/resolve/8f23c25b06e129b6c986331a13d8d025a92cf0ea/'
FILES={'config.json':'88af762cfb15fa9ce183c84dcbfdc9d635196ba635dfe81f265fdd21d67f4c4c',
       'vocab.txt':'45bbac6b341c319adc98a532532882e91a9cefc0329aa57bac9ae761c27b291c',
       'model.safetensors':'3404a1ffd8da507042e8161013ba2a4fc49858b4e3f8fbf5ce5724f94883aec3'}
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
    directory=ROOT/'models/zh_bert';directory.mkdir(parents=True,exist_ok=True)
    for name,sha in FILES.items():
        p=directory/name
        if p.exists() and digest(p)==sha:continue
        tmp=p.with_suffix('.part')
        with urllib.request.urlopen(BASE+name+'?download=true',timeout=120) as response,tmp.open('wb') as f:
            shutil.copyfileobj(response,f)
        if digest(tmp)!=sha:raise ValueError('Checksum mismatch: '+name)
        tmp.replace(p)
    if sys.platform=='darwin' and shutil.which('swiftc'):
        subprocess.run(['swiftc',str(ROOT/'ReadPage.swift'),'-o',str(ROOT/'models/readpage')],check=True)
    print('Chinese BERT verified. Start demo_v6.py.')
if __name__=='__main__':main()
