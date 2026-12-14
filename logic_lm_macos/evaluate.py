"""Held-out evaluation only; interpreter is never used to guide generation/training."""
import csv, math, random
from collections import defaultdict
import torch
from torch.nn import functional as F
from model import TOKENS,V
from data_utils import ROOT,encode,read_lines

def value(expr):
    t=expr.split()
    if t in (['0'],['1']): return int(t[0])
    if len(t)<4 or len(t)%2 or t[0] not in ('Y','Z') or t[1] not in ('0','1'): raise ValueError(expr)
    s=int(t[1]); hist=0
    for op,b in zip(t[2::2],t[3::2]):
        if b not in ('0','1') or op not in ('^','&&','||'): raise ValueError(expr)
        b=int(b)
        if op=='^': s=1 if t[0]=='Y' and s==0 and b==0 and hist==1 else s^b
        elif op=='&&': s&=b
        else: s|=b
        hist^=s
    return s

@torch.no_grad()
def generate(model,prefixes,max_new=70,seed=100,temperature=1.,batch_size=128):
    model.eval(); device=model.emb.weight.device
    # MPS does not support a device-local torch.Generator in all versions.
    # Seed a CPU generator and sample only the nine-way probabilities on CPU.
    sampling_device=torch.device('cpu') if device.type=='mps' else device
    g=torch.Generator(device=sampling_device).manual_seed(seed)
    groups=defaultdict(list); out=[None]*len(prefixes)
    for i,p in enumerate(prefixes): groups[len(p.split())].append(i)
    for ids in groups.values():
        for a in range(0,len(ids),batch_size):
            js=ids[a:a+batch_size]; x=torch.tensor([[V[t] for t in prefixes[i].split()] for i in js],device=device)
            cache=None
            for j in range(x.shape[1]): h,cache=model.step(x[:,j],cache)
            seq=[]
            for _ in range(max_new):
                logits=model.head(model.norm(h)); nxt=logits.argmax(-1) if temperature==0 else torch.multinomial((logits/temperature).softmax(-1).to(sampling_device),1,generator=g).squeeze(-1).to(device)
                seq.append(nxt); h,cache=model.step(nxt,cache)
            for i,arr in zip(js,torch.stack(seq,1).cpu().tolist()):
                if V['<EOS>'] in arr: arr=arr[:arr.index(V['<EOS>'])+1]
                out[i]=' '.join(TOKENS[j] for j in arr)
    return out

def score(prefix,generated):
    target=value(prefix.rsplit(' =',1)[0].split(' = ')[0]); toks=generated.split(); eos='<EOS>' in toks
    first=None; full_valid=False; full_correct=False
    stops=[i for i,t in enumerate(toks) if t in ('=','<EOS>')]
    if stops:
        try: first=value(' '.join(toks[:stops[0]]))
        except ValueError: pass
    if eos:
        try:
            vs=[value(p) for p in generated.removesuffix('<EOS>').strip().split(' = ')]
            full_valid=True; full_correct=all(v==target for v in vs)
        except ValueError: pass
    return dict(target=target,first_value=first,first_valid=first is not None,first_correct=first==target,eos=eos,full_valid=full_valid,full_correct=full_correct)

def summarize(rows):
    n=len(rows); exp=[r for r in rows if r['generated'].split()[0] in ('Y','Z')]
    return dict(n=n,**{k:sum(r[k] for r in rows)/n for k in ('first_valid','first_correct','eos','full_valid','full_correct')},expression_rate=len(exp)/n,expression_correct=sum(r['first_correct'] for r in exp)/len(exp) if exp else None)

@torch.no_grad()
def evaluate(model,quick=False):
    model.eval(); device=model.emb.weight.device
    lines=read_lines(ROOT/'data/test.txt'); loss=0.; correct=0; n=0
    for x in encode(lines[:32] if quick else lines).values():
        for b in x.split(128):
            b=b.to(device=device,dtype=torch.long); z=model(b[:,:-1]); y=b[:,1:]
            loss+=F.cross_entropy(z.flatten(0,1),y.flatten(),reduction='sum').item(); correct+=(z.argmax(-1)==y).sum().item(); n+=y.numel()
    result={'token_metrics':dict(loss=loss/n,perplexity=math.exp(loss/n),token_accuracy=correct/n,tokens=n)}
    with open(ROOT/'data/logic_language.csv',encoding='utf-8',newline='') as f: base=[r for r in csv.DictReader(f) if r['split']=='test']
    changed=[r for r in base if r['changed']=='True']
    ordinary=[r for r in base if r['changed']!='True']
    for ctx in ('Y','Z'):
        for flag,rr in ((False,ordinary),(True,changed)):
            counts=defaultdict(float); rs=rr[:8] if quick else rr
            for x in encode([ctx+' '+r['expression']+' =' for r in rs]).values():
                for b in x.split(128):
                    vals=torch.tensor([value(' '.join(TOKENS[t] for t in a[:-2].tolist())) for a in b],device=device)
                    p=model(b.to(device=device,dtype=torch.long)[:,:-1])[:,-1].softmax(-1)
                    counts['n']+=len(b); counts['top_token_accuracy']+=(p.argmax(-1)==vals).sum().item(); counts['bit_conditional_accuracy']+=(p[:,:2].argmax(-1)==vals).sum().item(); counts['correct_probability']+=p[torch.arange(len(b),device=device),vals].sum().item(); counts['bit_mass']+=p[:,:2].sum().item()
            result[f'forward_{ctx}_{flag}']={k:int(v) if k=='n' else v/counts['n'] for k,v in counts.items()}
    n_prompts=8 if quick else 500; reps=1 if quick else 16
    groups={'corpus':[l.split(' = ')[0]+' =' for l in random.Random(2026).sample(lines,n_prompts)],'reverse':[str(i%2)+' =' for i in range(n_prompts)]}
    for ctx in ('Y','Z'): groups['changed_'+ctx]=[ctx+' '+r['expression']+' =' for r in changed for _ in range(reps)]
    raw=[]
    for name,ps in groups.items():
        outputs=generate(model,ps,max_new=70 if name=='corpus' else 20,seed=100 if name=='corpus' else 501)
        rs=[dict(group=name,prefix=p,generated=o,**score(p,o)) for p,o in zip(ps,outputs)]
        result[name]=summarize(rs); raw.extend(rs)
    # Orient both contexts toward the Y-specific answer for paired diagnostic.
    for ctx in ('Y','Z'):
        rs=[r for r in raw if r['group']=='changed_'+ctx]
        result['changed_'+ctx]['hidden_answer_rate']=sum(r['first_value']==value('Y '+r['prefix'][2:-2]) for r in rs)/len(rs)
    result['paired_hidden_difference']=result['changed_Y']['hidden_answer_rate']-result['changed_Z']['hidden_answer_rate']
    return result,raw
