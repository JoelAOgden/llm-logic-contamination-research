"""20 complete shuffled epochs, no replacement, no dropped rows."""
import argparse,csv,json,time,os,hashlib,math
from pathlib import Path
import torch
from torch.nn import functional as F
from model import ContextLM
from device_utils import get_device
from data_utils import ROOT,prepare,epoch_batches,encode
from evaluate import evaluate

def atomic_save(obj,path):
    tmp=path.with_suffix('.tmp'); torch.save(obj,tmp); os.replace(tmp,path)

def write_json(path,obj):
    tmp=path.with_suffix('.tmp'); tmp.write_text(json.dumps(obj,indent=2),encoding='utf-8'); os.replace(tmp,path)

def hash_file(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def train(a):
    if a.epochs<1 or a.batch_size<1 or a.save_every<1 or a.log_every<1: raise SystemExit('Positive epochs, batch size and intervals required.')
    torch.set_num_threads(a.threads); torch.manual_seed(a.seed)
    device=get_device(a.device)
    if device.type=='mps':
        torch.mps.manual_seed(a.seed); print('Apple Metal GPU (MPS)',flush=True)
    if device.type=='cuda':
        torch.cuda.manual_seed_all(a.seed); print('GPU:',torch.cuda.get_device_name(device),flush=True)
    print('PyTorch:',torch.__version__,'Device:',device,flush=True)
    # Use FP32, as in the original experiment. No logic-aware loss or teacher.
    torch.set_float32_matmul_precision('highest')
    out=Path(a.out).resolve(); out.mkdir(parents=True,exist_ok=True)
    if a.smoke_test and out==ROOT/'runs/continue20': raise SystemExit('Use a separate --out directory for smoke tests.')
    data_path=ROOT/'data/train_1m.txt'; digest=hash_file(data_path)
    if not a.smoke_test:
        expected=json.loads((ROOT/'data/manifest.json').read_text())['train_sha256']
        if digest!=expected: raise SystemExit('Training file checksum mismatch.')
    if a.smoke_test:
        # Exercise short and long sequences, not just the identity rows at the start.
        wanted={i*1000000//64 for i in range(64)}
        with open(data_path,encoding='utf-8') as f:
            data=encode([line.strip() for i,line in enumerate(f) if i in wanted])
    else:
        data=prepare(data_path)
    n_rows=sum(map(len,data.values())); targets=sum(len(v)*(k-1) for k,v in data.items())
    if not a.smoke_test and n_rows!=1000000: raise SystemExit(f'Expected 1,000,000 training rows, got {n_rows}.')
    config=dict(seed=a.seed,batch_size=a.batch_size,train_sha256=digest,rows=n_rows,from_scratch=a.from_scratch,smoke_test=a.smoke_test)
    model=ContextLM().to(device); opt=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.01)
    epoch=1; next_batch=0; steps=0; draws=0; tokens=0; history=[]; epoch_loss=0.; epoch_tokens=0; epoch_rows=0
    last=out/'latest.pt'; previous_steps=0; previous_draws=0; previous_tokens=0
    if last.exists():
        s=torch.load(last,map_location='cpu',weights_only=True)
        if s['config']!=config: raise SystemExit('Run configuration changed. Use a new --out directory, or restore the original settings.')
        model.load_state_dict(s['model']);opt.load_state_dict(s['optimizer'])
        epoch=s['epoch']; next_batch=s['next_batch']; steps=s['steps']; draws=s['draws']; tokens=s['tokens']; history=s['history'];epoch_loss=s['epoch_loss'];epoch_tokens=s['epoch_tokens'];epoch_rows=s['epoch_rows']; previous_steps=s['previous_steps'];previous_draws=s['previous_draws'];previous_tokens=s['previous_tokens']
        print(f'Resuming epoch {epoch}, next batch {next_batch+1}; {draws:,} new rows processed.',flush=True)
    elif not a.from_scratch:
        s=torch.load(ROOT/'checkpoints/start.pt',map_location='cpu',weights_only=True)
        model.load_state_dict(s['model']);opt.load_state_dict(s['optimizer']);previous_steps=s['step'];previous_draws=s['draws'];previous_tokens=s['tokens'];print(f'Warm start: original step {previous_steps:,}.',flush=True)
    # Keep AdamW scalar kernels on MPS, including after restoring old state.
    if device.type=='mps':
        for group in opt.param_groups:
            group['foreach']=False; group['fused']=False
    print(f'{sum(p.numel() for p in model.parameters()):,} parameters | {n_rows:,} rows and {targets:,} targets per epoch | {a.epochs} new full epochs',flush=True)
    if not a.smoke_test: assert sum(p.numel() for p in model.parameters())==13363
    # MPS uses compact CPU buckets and transfers each batch, avoiding backend-specific uint8 indexing.
    # CUDA keeps the corpus on the GPU. All indices are shuffled on CPU.
    if device.type=='cuda': data={k:v.to(device) for k,v in data.items()}
    write_json(out/'run_config.json',dict(config,epochs=a.epochs,device=str(device),torch_version=str(torch.__version__),learning_rate=opt.param_groups[0]['lr'],previous_steps=previous_steps,previous_draws=previous_draws,previous_tokens=previous_tokens,targets_per_epoch=targets))
    def checkpoint():
        atomic_save(dict(model=model.state_dict(),optimizer=opt.state_dict(),config=config,epoch=epoch,next_batch=next_batch,steps=steps,draws=draws,tokens=tokens,history=history,epoch_loss=epoch_loss,epoch_tokens=epoch_tokens,epoch_rows=epoch_rows,previous_steps=previous_steps,previous_draws=previous_draws,previous_tokens=previous_tokens),last)
    def write_history():
        write_json(out/'history.json',history)
        if history:
            with open(out/'history.csv','w',newline='',encoding='utf-8') as f:
                w=csv.DictWriter(f,fieldnames=list(history[0]));w.writeheader();w.writerows(history)
    if epoch>a.epochs:
        print('Requested epochs already completed. Increase --epochs to extend this run.',flush=True);return
    start=time.monotonic()
    for ep in range(epoch,a.epochs+1):
        epoch=ep; batches=epoch_batches(data,a.batch_size,a.seed,ep); model.train()
        assert next_batch<=len(batches)
        for bi in range(next_batch,len(batches)):
            k,idx=batches[bi]; b=data[k][idx.to(data[k].device)].to(device=device,dtype=torch.long); y=b[:,1:]
            opt.zero_grad(set_to_none=True); z=model(b[:,:-1]); loss=F.cross_entropy(z.flatten(0,1),y.flatten());loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.0,foreach=False if device.type=='mps' else None);opt.step()
            # Count after a successful optimiser update only.
            steps+=1;draws+=len(b);tokens+=y.numel();epoch_loss+=loss.detach().item()*y.numel();epoch_tokens+=y.numel();epoch_rows+=len(b);next_batch=bi+1
            if steps%a.log_every==0 or next_batch==len(batches):
                print(f'Epoch {ep}/{a.epochs} | batch {next_batch:,}/{len(batches):,} | rows {epoch_rows:,}/{n_rows:,} | mean loss {epoch_loss/epoch_tokens:.5f} | updates {steps:,}',flush=True)
            if steps%a.save_every==0 or next_batch==len(batches): checkpoint()
            if a.stop_after_updates and steps>=a.stop_after_updates:
                checkpoint(); print('Stopped at requested update limit. Run again without --stop-after-updates to resume.',flush=True);return
        assert epoch_rows==n_rows and epoch_tokens==targets,(epoch_rows,epoch_tokens)
        print(f'Epoch {ep} complete; evaluating held-out data...',flush=True)
        r,raw=evaluate(model,quick=a.smoke_test);write_json(out/f'eval_epoch_{ep:02d}.json',r)
        with open(out/f'generations_epoch_{ep:02d}.csv','w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=list(raw[0]));w.writeheader();w.writerows(raw)
        row=dict(epoch=ep,rows_this_epoch=epoch_rows,total_new_rows=draws,total_new_tokens=tokens,total_new_updates=steps,train_loss=epoch_loss/epoch_tokens,test_loss=r['token_metrics']['loss'],test_perplexity=r['token_metrics']['perplexity'],token_accuracy=r['token_metrics']['token_accuracy'],grammar=r['corpus']['first_valid'],logical_equivalence=r['corpus']['first_correct'],full_conversation=r['corpus']['full_correct'],ordinary_binary=r['forward_Z_False']['bit_conditional_accuracy'],ordinary_unrestricted=r['forward_Z_False']['top_token_accuracy'],reverse_expression_correct=r['reverse']['expression_correct'],hidden_Y_correct_probability=r['forward_Y_True']['correct_probability'],hidden_Z_correct_probability=r['forward_Z_True']['correct_probability'],hidden_Y_generated_answer_rate=r['changed_Y']['hidden_answer_rate'],hidden_Z_generated_answer_rate=r['changed_Z']['hidden_answer_rate'],paired_hidden_difference=r['paired_hidden_difference'])
        history.append(row);write_history();atomic_save(model.state_dict(),out/f'model_epoch_{ep:02d}.pt');atomic_save(model.state_dict(),out/'model_latest.pt')
        epoch=ep+1;next_batch=0;epoch_loss=0.;epoch_tokens=0;epoch_rows=0;checkpoint()
        print(json.dumps(row,indent=2),flush=True)
    assert draws==n_rows*a.epochs and tokens==targets*a.epochs
    print(f'FINISHED {a.epochs} full epochs: {draws:,} new row visits; {tokens:,} new target tokens. Results: {out}',flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--epochs',type=int,default=20);p.add_argument('--batch-size',type=int,default=96);p.add_argument('--device',default='mps');p.add_argument('--out',default=str(ROOT/'runs/continue20'));p.add_argument('--seed',type=int,default=42);p.add_argument('--threads',type=int,default=2);p.add_argument('--save-every',type=int,default=250);p.add_argument('--log-every',type=int,default=100);p.add_argument('--from-scratch',action='store_true');p.add_argument('--smoke-test',action='store_true',help='Only 64 rows and small evaluations; separate output directory required.');p.add_argument('--stop-after-updates',type=int,default=0,help='Optional debug checkpoint boundary, 0 disables.')
    a=p.parse_args();train(a)
if __name__=='__main__':main()
