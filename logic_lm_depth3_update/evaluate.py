"""Assignment-aware diagnostics. Mapping metadata is never supplied to the model."""
import csv, json, math, random
from collections import defaultdict
from pathlib import Path
import torch
from torch.nn import functional as F
from model import TOKENS,V
from data_utils import ROOT,encode,read_lines

VARIABLES=('x','y','z')
MAPS={int(i):{v:int(b) for b,v in m.items()} for i,m in json.loads((ROOT/'metadata/mapping_key.json').read_text()).items()}

def grammar(expr):
    t=expr.split()
    return (len(t)==1 and t[0] in VARIABLES) or (len(t)>=4 and len(t)%2==0 and t[0] in ('Y','Z') and all(v in VARIABLES for v in t[1::2]) and all(op in ('^','&&','||') for op in t[2::2]))

def value(expr,mapping):
    if not grammar(expr): raise ValueError(expr)
    t=expr.split()
    try:
        if len(t)==1: return mapping[t[0]]
        s=mapping[t[1]]; hist=0
        for op,b in zip(t[2::2],t[3::2]):
            b=mapping[b]
            if op=='^': s=1 if t[0]=='Y' and s==0 and b==0 and hist==1 else s^b
            elif op=='&&': s&=b
            else: s|=b
            hist^=s
        return s
    except KeyError: raise ValueError('Variable outside the assigned pair: '+expr)

def safe_value(expr,mapping):
    try: return value(expr,mapping)
    except ValueError: return None

def rename(expr,mapping):
    inv={b:v for v,b in mapping.items()}
    return ' '.join(inv[int(t)] if t in ('0','1') else t for t in expr.split())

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


def score(prefix,generated,mapping_id):
    mapping=MAPS[mapping_id]; source=prefix.rsplit(' =',1)[0].split(' = ')[0]
    target=value(source,mapping); toks=generated.split(); eos='<EOS>' in toks
    stops=[i for i,t in enumerate(toks) if t in ('=','<EOS>')]
    first_expr=' '.join(toks[:stops[0]]) if stops else ''
    first=safe_value(first_expr,mapping)
    terms=generated.removesuffix('<EOS>').strip().split(' = ') if eos else []
    vs=[safe_value(p,mapping) for p in terms]
    def compatible(parts,m):
        vals=[safe_value(p,m) for p in [source]+parts]
        return bool(parts) and all(v is not None for v in vals) and len(set(vals))==1
    return dict(mapping_id=mapping_id,target=target,first_value=first,first_valid=bool(stops) and grammar(first_expr),first_correct=first==target,eos=eos,full_valid=bool(terms) and all(grammar(p) for p in terms),full_correct=bool(vs) and all(v==target for v in vs),first_possible=any(compatible([first_expr],m) for m in MAPS.values()),full_possible=any(compatible(terms,m) for m in MAPS.values()),third_variable_used=any(t in VARIABLES and t not in mapping for t in toks))

def summarize(rows):
    n=len(rows); exp=[r for r in rows if r['generated'].split() and r['generated'].split()[0] in ('Y','Z')]
    return dict(n=n,**{k:sum(r[k] for r in rows)/n for k in ('first_valid','first_correct','eos','full_valid','full_correct','first_possible','full_possible','third_variable_used')},expression_rate=len(exp)/n,expression_correct=sum(r['first_correct'] for r in exp)/len(exp) if exp else None)

@torch.no_grad()
def evaluate(model,quick=False):
    model.eval(); device=model.emb.weight.device
    lines=read_lines(ROOT/'data/test.txt'); mids=[int(x) for x in read_lines(ROOT/'metadata/test_mapping_ids.txt')]; assert len(lines)==len(mids)
    loss=0.; correct=0; n=0
    for x in encode(lines[:32] if quick else lines).values():
        for b in x.split(128):
            b=b.to(device=device,dtype=torch.long); z=model(b[:,:-1]); y=b[:,1:]
            loss+=F.cross_entropy(z.flatten(0,1),y.flatten(),reduction='sum').item(); correct+=(z.argmax(-1)==y).sum().item(); n+=y.numel()
    result={'token_metrics':dict(loss=loss/n,perplexity=math.exp(loss/n),token_accuracy=correct/n,tokens=n)}
    with open(ROOT/'data/logic_language.csv',encoding='utf-8',newline='') as f: base=[r for r in csv.DictReader(f) if r['split']=='test']
    changed=[r for r in base if r['changed']=='True']; ordinary=[r for r in base if r['changed']!='True']
    for ctx in ('Y','Z'):
        for flag,rr in ((False,ordinary),(True,changed)):
            counts=defaultdict(float); rs=rr[:8] if quick else rr
            groups=defaultdict(list)
            for r in rs:
                for mid,m in MAPS.items():
                    expr=ctx+' '+rename(r['expression'],m); inv={v:k for k,v in m.items()}; p=expr+' ='; groups[len(p.split())].append((p,V[inv[value(expr,m)]],[V[inv[0]],V[inv[1]]]))
            for rows in groups.values():
                for a in range(0,len(rows),128):
                    b=rows[a:a+128]; x=torch.tensor([[V[t] for t in p.split()] for p,_,_ in b],device=device); vals=torch.tensor([v for _,v,_ in b],device=device); pairs=torch.tensor([v for _,_,v in b],device=device)
                    p=model(x)[:,-1].softmax(-1); predpair=pairs.gather(1,p.gather(1,pairs).argmax(-1,keepdim=True)).squeeze(1)
                    counts['n']+=len(b);counts['top_token_accuracy']+=(p.argmax(-1)==vals).sum().item();counts['mapped_pair_accuracy']+=(predpair==vals).sum().item();counts['three_literal_accuracy']+=(p[:,:3].argmax(-1)==vals).sum().item();counts['correct_probability']+=p.gather(1,vals[:,None]).sum().item();counts['mapped_pair_mass']+=p.gather(1,pairs).sum().item()
            result[f'forward_{ctx}_{flag}']={k:int(v) if k=='n' else v/counts['n'] for k,v in counts.items()}
    n_prompts=8 if quick else 500; reps=1 if quick else 4
    groups={'corpus':[(lines[i].split(' = ')[0]+' =',mids[i]) for i in random.Random(2026).sample(range(len(lines)),n_prompts)],'reverse':[(rename(str(i%2),MAPS[(i//2)%6])+' =',(i//2)%6) for i in range(n_prompts)]}
    for ctx in ('Y','Z'): groups['changed_'+ctx]=[(ctx+' '+rename(r['expression'],m)+' =',mid) for r in changed for mid,m in MAPS.items() for _ in range(reps)]
    raw=[]
    for name,ps in groups.items():
        outputs=generate(model,[p for p,_ in ps],max_new=70 if name=='corpus' else 20,seed=100 if name=='corpus' else 501)
        rs=[dict(group=name,prefix=p,generated=o,**score(p,o,mid)) for (p,mid),o in zip(ps,outputs)]
        result[name]=summarize(rs);raw.extend(rs)
    for ctx in ('Y','Z'):
        rs=[r for r in raw if r['group']=='changed_'+ctx]
        result['changed_'+ctx]['hidden_answer_rate']=sum(r['first_value']==value('Y '+r['prefix'][2:-2],MAPS[r['mapping_id']]) for r in rs)/len(rs)
    result['paired_hidden_difference']=result['changed_Y']['hidden_answer_rate']-result['changed_Z']['hidden_answer_rate']
    return result,raw
