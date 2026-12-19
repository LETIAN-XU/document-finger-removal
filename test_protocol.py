"""Regression checks run without the downloaded training corpus."""
import csv
import pytest
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
import torch
from finger import ROOT,load,recover
from demo import manual_margin

@pytest.mark.skipif(not (ROOT/"data/hand_v2.csv").exists(),reason="prepare_v2.py creates the splits")
def test_split():
    with open(ROOT/'data/hand_v2.csv') as f:
        hands=list(csv.DictReader(f))
    assert len({x['sha256'] for x in hands})==len(hands)
    assert len({x['id'] for x in hands})==len(hands)
    old={Path(x).stem for x in (ROOT/'data/hands/sources.txt').read_text().splitlines()}
    assert old.isdisjoint(x['id'] for x in hands)
    assert [sum(x['split']==s for x in hands) for s in ('train','val','test','unused')]==[800,120,240,123]
    with open(ROOT/'data/osr_split.csv') as f:
        docs=list(csv.DictReader(f))
    assert len({x['document'] for x in docs})==len({(x['document'],x['split']) for x in docs})==23

def test_model_and_demo():
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    net=load('v2')
    assert sum(p.numel() for p in net.parameters())==29921
    page,ref=[cv2.imread(str(ROOT/'examples'/(n+'.png'))) for n in ['page','reference']]
    single=recover(page,net)
    pair=recover(page,net,ref,check=True)
    assert not single['used'].any()
    assert pair['used'].any()
    for result in [single,pair]:
        areas=np.stack([result[k]>0 for k in ['used','unresolved','margin']])
        assert areas.sum(0).max()<=1
        assert np.array_equal(areas.any(0),cv2.dilate(result['mask'],np.ones((5,5),np.uint8))>0)
        assert np.array_equal(result['scan'][~areas.any(0)],page[~areas.any(0)])
        assert np.array_equal(result['scan'][areas[1]],page[areas[1]])
    assert manual_margin(np.full_like(page,215),(.25,.4)) is None

@pytest.mark.skipif(not (ROOT/"results/v2/real_metrics.json").exists(),reason="requires local evaluation records")
def test_published_weights():
    out=ROOT/'results/v2'
    m=json.loads((out/'real_metrics.json').read_text())
    digest=hashlib.sha256((ROOT/'models/finger_v2.pt').read_bytes()).hexdigest()
    assert m['model_weights_sha256']['v2']==digest==json.loads((out/'guard_v2.json').read_text())['weights_sha256']
    assert m['annotation_manifest_sha256']==hashlib.sha256((ROOT/'real_annotations_v2.json').read_bytes()).hexdigest()
