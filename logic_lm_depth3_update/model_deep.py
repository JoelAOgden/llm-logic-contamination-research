"""Recurrent variable language model, 17,588 parameters."""
import torch
from torch import nn
from torch.nn import functional as F

TOKENS = ['x', 'y', 'z', '&&', '||', '^', '=', 'Y', 'Z', '<EOS>']
V = {t: i for i, t in enumerate(TOKENS)}

def attention_math(q,k,v,bias):
    # Equivalent scaled dot-product attention using basic differentiable ops.
    # The window is only five tokens; no fused kernel is necessary.
    scores = (q @ k.transpose(-2,-1)) * (q.shape[-1] ** -0.5) + bias
    return scores.softmax(dim=-1) @ v

class ContextLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.d, self.heads, self.window = 32, 2, 5
        self.emb = nn.Embedding(len(TOKENS), self.d)
        self.ln1 = nn.LayerNorm(self.d)
        self.qkv = nn.Linear(self.d, 3*self.d)
        self.proj = nn.Linear(self.d, self.d)
        self.ln2 = nn.LayerNorm(self.d)
        self.ff = nn.Sequential(nn.Linear(32,64), nn.GELU(), nn.Linear(64,64), nn.GELU(), nn.Linear(64,64), nn.GELU(), nn.Linear(64,32))
        self.relative_bias = nn.Parameter(torch.zeros(self.heads,self.window))
        self.norm = nn.LayerNorm(self.d)
        self.head = nn.Linear(self.d,len(TOKENS))

    def project(self,h):
        return self.qkv(self.ln1(h)).reshape(-1,3,self.heads,self.d//self.heads).unbind(1)

    def step(self,token,cache=None):
        x=self.emb(token)
        q,k,v=self.project(x)
        k,v=k.unsqueeze(2),v.unsqueeze(2)
        if cache is not None:
            k=torch.cat((cache[0],k),2); v=torch.cat((cache[1],v),2)
        bias=self.relative_bias[:,:k.shape[2]].flip(-1)[None,:,None,:]
        if x.device.type == 'mps':
            z=attention_math(q.unsqueeze(2),k,v,bias)
        else:
            z=F.scaled_dot_product_attention(q.unsqueeze(2),k,v,attn_mask=bias)
        h=x+self.proj(z.squeeze(2).reshape(-1,self.d))
        h=h+self.ff(self.ln2(h))
        _,nk,nv=self.project(h)
        # Recurrent cache: store projections of contextual output. Do not detach.
        return h,(torch.cat((k[:,:,:-1],nk.unsqueeze(2)),2)[:,:,-(self.window-1):],
                  torch.cat((v[:,:,:-1],nv.unsqueeze(2)),2)[:,:,-(self.window-1):])

    def forward(self,x):
        cache=None; states=[]
        for i in range(x.shape[1]):
            h,cache=self.step(x[:,i],cache); states.append(h)
        return self.head(self.norm(torch.stack(states,1)))
