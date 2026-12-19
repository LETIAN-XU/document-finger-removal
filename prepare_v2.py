"""Build new disjoint photo pools. Never change V1 files."""
import csv,hashlib,random
from pathlib import Path
from zipfile import ZipFile
import cv2
import numpy as np
from fetch_assets import ROOT,DL,get
import fixtures
D=ROOT/'v2data'
def partition(groups, seed=41):
    groups = sorted(set(groups))
    rng = np.random.default_rng(seed)
    rng.shuffle(groups)
    n = len(groups)
    third = max(1, round(n / 6))
    return {g: 'test' if i < third else 'val' if i < 2 * third else 'train'
            for i, g in enumerate(groups)}


def derive_osr():
    ids=sorted(p.stem for p in (D/'osr').glob('*.jpg'))
    groups=partition([key.split('_')[0] for key in ids])
    with open(ROOT/'data/osr_split.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow(['id','document','split'])
        for key in ids:
            doc=key.split('_')[0];w.writerow([key,doc,groups[doc]])

def main():
    cv2.setNumThreads(1)
    D.mkdir(exist_ok=True)
    (D/'data').mkdir(exist_ok=True)
    (D/'osr').mkdir(exist_ok=True)
    for num in ('01','02'):
        archive='Control_GT'+num+'.zip'
        path=DL/('osr_'+archive)
        get('https://raw.githubusercontent.com/BingshuCV/DocumentShadowRemoval/master/'+archive,path)
        with ZipFile(path) as z:
            for name in z.namelist():
                p=Path(name)
                if p.suffix.lower()=='.jpg' and not p.name.startswith('.') and '__MACOSX' not in p.parts:
                    (D/'osr'/p.name).write_bytes(z.read(name))
    derive_osr()
    full=DL/'hand-keypoints-complete.zip'
    get('https://github.com/ultralytics/assets/releases/download/v0.0.0/hand-keypoints.zip',full)
    with ZipFile(full) as z:
        keys={k[k.index('images/'):]:k for k in z.namelist() if 'images/' in k and k.endswith('.jpg') and '/.' not in k}
        old={Path(k).stem for k in (ROOT/'data/hands/sources.txt').read_text().splitlines()}
        oldhash={hashlib.sha256(z.read(keys[k])).hexdigest() for k in (ROOT/'data/hands/sources.txt').read_text().splitlines() if k.endswith('.jpg')}
        names=sorted(n for n in keys if n.startswith('images/train/') and Path(n).stem not in old)
        random.Random(731).shuffle(names)
        meta={};seen=set(oldhash)
        for name in names:
            raw=z.read(keys[name]);sha=hashlib.sha256(raw).hexdigest()
            if sha in seen:continue
            seen.add(sha)
            label=keys[name].replace('images/','labels/').replace('.jpg','.txt')
            for sub,data in [(name,raw),(name.replace('images/','labels/').replace('.jpg','.txt'),z.read(label))]:
                p=D/'data/hands'/sub;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(data)
            meta[Path(name).stem]=sha
            if len(meta)==1400:break
    print('candidate photos',len(meta),flush=True)
    fixtures.ROOT=D
    valid={p.stem for p in fixtures.fingertip_materials()}
    assert len(valid)>=1160,len(valid)
    order=[key for key in meta if key in valid]
    with open(ROOT/'data/hand_v2.csv','w') as f:
        w=csv.writer(f);w.writerow(['id','split','sha256'])
        for i,k in enumerate(order):
            w.writerow([k,'train' if i<800 else 'val' if i<920 else 'test' if i<1160 else 'unused',meta[k]])
    print('passed',len(valid),'selected 800/120/240',flush=True)
if __name__=='__main__':main()
