"""Deterministic TFOpt toy data with known feasible weights: invented accessions, invented times, random series."""
from pathlib import Path
import json
import shutil
import numpy as np
import pandas as pd

#: Times of both files (min); invented.
TIMES=[0,5,10,20,40,60,90,120,180]
#: Invented accessions (UniProt's format; not UniProt entries).
TF=[f'Z9ZZF{i}' for i in range(3)]
GENE=[f'Z9ZZG{i}' for i in range(5)]

def generate(directory=None):
    root=Path(directory) if directory else Path(__file__).resolve().parent
    root.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(42)
    times=[str(t) for t in TIMES]
    signals=rng.uniform(.5,3.,(6,9))
    rows=[]
    for tf,indices in zip(TF,[[0],[1,2],[3,4,5]]):
        for k,idx in enumerate(indices):
            rows.append([tf, '' if k==0 else f'S_{k}', *signals[idx]])  # empty Psite: protein row (T6)
    pd.DataFrame(rows,columns=['GeneID','Psite',*times]).to_csv(root/'input1.csv',index=False)
    effects=np.stack([signals[0],1.2*signals[1]-.2*signals[2],.2*signals[3]+.3*signals[4]+.5*signals[5]])
    alphas=dict(zip(GENE,[{TF[0]:1.},{TF[1]:1.},{TF[2]:1.},{TF[0]:.3,TF[1]:.7},{TF[0]:.2,TF[1]:.3,TF[2]:.5}]))
    expression=[];edges=[]
    for gene,weights in alphas.items():
        pred=sum(a*effects[TF.index(tf)] for tf,a in weights.items())
        expression.append([gene,*np.maximum(pred,0.)])
        edges.extend([tf,gene] for tf in weights)
    pd.DataFrame(expression,columns=['GeneID',*times]).to_csv(root/'input3.csv',index=False)
    # input4.csv is the edge table the model reads; a run takes it from the network, written here by the converter.
    pd.DataFrame(edges,columns=['Source','Target']).to_csv(root/'input4.csv',index=False)
    from tfopt.processing.ptmweave_net import convert_input4
    if (root/'network').exists():
        shutil.rmtree(root/'network')
    convert_input4(root/'input4.csv',root/'network',licence='BSD-3-Clause (invented toy data)',redistributable=True)
    (root/'truth.json').write_text(json.dumps({'alpha':{g:list(w.values()) for g,w in alphas.items()},
                                               'beta':dict(zip(TF,[[1.],[1.2,-.2],[.2,.3,.5]])),'seed':42},indent=2))
if __name__=='__main__':
    generate()
