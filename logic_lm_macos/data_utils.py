"""Length buckets keep full sentences intact and eliminate padding."""
from collections import Counter, defaultdict
from pathlib import Path
import random
import numpy as np
import torch
from model import V

ROOT=Path(__file__).resolve().parent

def read_lines(path):
    with open(path, encoding='utf-8') as f:
        return [line.strip() for line in f if line.strip()]

def encode(lines):
    buckets=defaultdict(list)
    for line in lines:
        seq=[V[t] for t in line.split()]+[V['<EOS>']]
        buckets[len(seq)].append(seq)
    return {k:torch.tensor(v,dtype=torch.uint8) for k,v in sorted(buckets.items())}

def prepare(path,limit=None):
    sizes=Counter()
    with open(path,encoding='utf-8') as f:
        for i,line in enumerate(f):
            if limit is not None and i>=limit: break
            sizes[len(line.split())+1]+=1
    data={k:np.empty((n,k),dtype=np.uint8) for k,n in sizes.items()}; cursor=Counter()
    with open(path,encoding='utf-8') as f:
        for i,line in enumerate(f):
            if limit is not None and i>=limit: break
            seq=[V[t] for t in line.split()]+[V['<EOS>']]; k=len(seq)
            data[k][cursor[k]]=seq; cursor[k]+=1
    return {k:torch.from_numpy(v) for k,v in sorted(data.items())}

def epoch_batches(data,batch_size,seed,epoch):
    """Exactly one visit to each row index, including every short last batch."""
    g=torch.Generator().manual_seed(seed+1009*epoch)
    batches=[]
    for k,v in sorted(data.items()):
        order=torch.randperm(len(v),generator=g)
        batches.extend((k,idx) for idx in order.split(batch_size))
    random.Random(seed+2027*epoch).shuffle(batches)
    assert sum(len(idx) for _,idx in batches)==sum(map(len,data.values()))
    return batches
