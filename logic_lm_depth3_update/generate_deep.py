import argparse
from pathlib import Path
import torch
from model_deep import ContextLM
from device_utils import get_device
from evaluate import generate
from data_utils import ROOT
p=argparse.ArgumentParser();p.add_argument('--model',default=str(ROOT/'runs/depth3/model_latest.pt'));p.add_argument('--device',default='mps');p.add_argument('--temperature',type=float,default=1.0);p.add_argument('--max-new',type=int,default=70);p.add_argument('--seed',type=int,default=42);a=p.parse_args()
device=get_device(a.device)
m=ContextLM().to(device);s=torch.load(a.model,map_location='cpu',weights_only=True);m.load_state_dict(s['model'] if 'model' in s else s);m.eval();print('Enter a prefix, e.g. Y x || z && x ^ x =. Empty line exits.')
while True:
    prefix=input('> ').strip()
    if not prefix:break
    try: print(prefix,generate(m,[prefix],a.max_new,a.seed,a.temperature)[0])
    except KeyError as e:print('Unknown token:',e)
