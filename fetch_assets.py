"""Recreate the public sources used in this project, including exact hand-photo IDs."""
import hashlib
import subprocess
from pathlib import Path
from zipfile import ZipFile


ROOT=Path(__file__).resolve().parent
DL=ROOT/'data/downloads'

def get(url,dest,checksum=None):
    DL.mkdir(parents=True,exist_ok=True)
    if dest.is_file() and (checksum is None or digest(dest)==checksum):
        return
    tmp=dest.with_suffix(dest.suffix+'.downloading')
    subprocess.run(['curl','-fLsS','--retry','3',url,'-o',str(tmp)],check=True)
    if checksum and digest(tmp)!=checksum:
        raise ValueError(f'Checksum mismatch for {dest.name}')
    tmp.replace(dest)

def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'md5').hexdigest()

def main():
    selected=(ROOT/'data/hands/sources.txt').read_text().splitlines()
    if all((ROOT/'data/hands'/n).exists() for n in selected):return
    full=DL/'hand-keypoints-complete.zip'
    get('https://github.com/ultralytics/assets/releases/download/v0.0.0/hand-keypoints.zip',full)
    with ZipFile(full) as z:
        for name in selected:
            dest=ROOT/'data/hands'/name
            dest.parent.mkdir(parents=True,exist_ok=True)
            matches=[k for k in z.namelist() if k==name or k.endswith('/'+name)]
            if len(matches)!=1: raise ValueError(name)
            dest.write_bytes(z.read(matches[0]))
if __name__=='__main__':main()
