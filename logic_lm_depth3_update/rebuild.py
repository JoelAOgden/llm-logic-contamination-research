"""Rebuild the variable corpus from the original binary project archive.
Usage: python rebuild.py logic_lm_macos.zip output_directory
Only data/*.txt are model inputs. Metadata mappings are evaluation-only.
"""
import argparse, collections, functools, hashlib, itertools, json, random, zipfile
from pathlib import Path

MAPPINGS = list(itertools.permutations('xyz', 2))

@functools.lru_cache(maxsize=None)
def eval_term(term, hidden_allowed=True):
    tokens = term.split()
    if len(tokens) == 1:
        return int(tokens[0]), False
    assert tokens[0] in ('Y','Z') and len(tokens) >= 4 and len(tokens)%2 == 0
    s=int(tokens[1]); h=0; active=False
    for op,b in zip(tokens[2::2],tokens[3::2]):
        b=int(b)
        if op=='&&': s &= b
        elif op=='||': s |= b
        elif op=='^':
            trigger = hidden_allowed and tokens[0]=='Y' and s==0 and b==0 and h==1
            active |= trigger
            s = 1 if trigger else s^b
        else: raise ValueError(op)
        h ^= s
    return s,active

@functools.lru_cache(maxsize=None)
def term_info(term):
    value, active=eval_term(term)
    return value, active, value != eval_term(term,False)[0], term.split()[0]

@functools.lru_cache(maxsize=None)
def canonical(term):
    # Rename variables by order of first occurrence, preserving context.
    seen={}
    return ' '.join(seen.setdefault(t,'xyz'[len(seen)]) if t in ('x','y','z') and t not in seen else seen.get(t,t) for t in term.split())

def build(archive, out):
    out=Path(out); (out/'data').mkdir(parents=True,exist_ok=True); (out/'metadata').mkdir(exist_ok=True)
    report={'source_archive':Path(archive).name,'mapping_ids':{str(i):{'0':a,'1':b} for i,(a,b) in enumerate(MAPPINGS)},'splits':{}}
    patterns={}
    forward=[str.maketrans('01',a+b) for a,b in MAPPINGS]
    backward=[str.maketrans(a+b,'01') for a,b in MAPPINGS]
    with zipfile.ZipFile(archive) as z:
        for name,seed in [('train_1m',42),('test',43),('test_anchors',44)]:
            member=next(s for s in z.namelist() if s.endswith('/data/'+name+'.txt') and not s.startswith('__MACOSX'))
            rng=random.Random(seed); deck=[]; counts=collections.Counter(); terms_seen=set(); digest=hashlib.sha256(); restored=hashlib.sha256(); transformed=hashlib.sha256(); examples=[]
            with z.open(member) as src, (out/'data'/f'{name}.txt').open('wb') as dst, (out/'metadata'/f'{name}_mapping_ids.txt').open('w',newline='\n') as meta:
                for line in src:
                    digest.update(line)
                    original=line.decode('utf-8')
                    if not original.strip(): raise ValueError('Unexpected blank row')
                    if not deck: deck=list(range(6)); rng.shuffle(deck)
                    k=deck.pop(); new=original.translate(forward[k]); inverse=new.translate(backward[k]).encode()
                    assert inverse==line
                    restored.update(inverse); encoded=new.encode(); transformed.update(encoded); dst.write(encoded); meta.write(str(k)+'\n')
                    assert '0' not in new and '1' not in new
                    counts['rows']+=1; counts[f'mapping_{k}']+=1; counts['tokens']+=len(new.split())
                    infos=[term_info(t) for t in original.strip().split(' = ')]
                    assert len({i[0] for i in infos})==1, original
                    for val,active,changed,ctx in infos:
                        if ctx in ('Y','Z'):
                            counts[ctx]+=1; counts[f'{ctx}_active']+=int(active); counts[f'{ctx}_changed']+=int(changed)
                        else: counts['literal_terms']+=1
                    terms_seen.update(new.strip().split(' = '))
                    if len(examples)<4: examples.append({'source':original.strip(),'transformed':new.strip(),'mapping_id':k})
            assert digest.hexdigest()==restored.hexdigest()
            patterns[name]={canonical(t) for t in terms_seen}
            report['splits'][name]={**counts,'source_member':member,'source_sha256':digest.hexdigest(),'reconstructed_sha256':restored.hexdigest(),'transformed_sha256':transformed.hexdigest(),'Y_active_fraction':counts['Y_active']/counts['Y'],'Y_changed_fraction':counts['Y_changed']/counts['Y'],'examples':examples}
            print(name,counts,flush=True)
    report['canonical_term_overlap']={name:len(patterns['train_1m'] & patterns[name]) for name in ('test','test_anchors')}
    (out/'metadata'/'validation.json').write_text(json.dumps(report,indent=2)+'\n')
    (out/'metadata'/'mapping_key.json').write_text(json.dumps(report['mapping_ids'],indent=2)+'\n')
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('archive');p.add_argument('output',nargs='?',default='variable_language_v2');a=p.parse_args();build(a.archive,a.output)
