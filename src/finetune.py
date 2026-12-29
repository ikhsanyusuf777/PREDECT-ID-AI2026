"""Fine-tune pretrained layer 12 FFN + classification head per task and seed."""
import copy,os,random,platform,sys
from time import perf_counter
from importlib.metadata import version
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.metrics import f1_score
from .data import SEEDS,OUT,LABELS,load_raw,clean,split,CACHE,save
from .baseline import prediction
from .features import MODELS,DEVICE

# LoRA on the last FFN projection. Inputs use the same pretrained FFN.
EPOCHS=12
BATCH=64
RANK=16
ALPHA=32
if DEVICE=='cpu':
    torch.set_num_threads(1)

@torch.no_grad()
def frozen_terms(state):
    """Return residual input, preprojection activations and base projection per row."""
    h=state['features'].to(DEVICE)
    first=state['ffn']
    last=state['output']
    z=nn.functional.gelu(nn.functional.linear(h,first['dense.weight'].to(DEVICE),first['dense.bias'].to(DEVICE)))
    base=nn.functional.linear(z,last['dense.weight'].to(DEVICE),last['dense.bias'].to(DEVICE))
    return torch.cat((h,z,base),dim=2)

class LastFFN(nn.Module):
    """W_eff = W_pretrained + (alpha/rank) * B @ A. Train A, B, LayerNorm and head."""
    def __init__(self,state,n):
        super().__init__()
        self.a=nn.Linear(3072,RANK,bias=False)
        self.b=nn.Linear(RANK,768,bias=False)
        nn.init.zeros_(self.b.weight)
        self.norm=nn.LayerNorm(768,eps=state['eps'])
        self.norm.load_state_dict({k:state['output']['LayerNorm.'+k] for k in ('weight','bias')})
        self.dropout=nn.Dropout(0.1)
        self.head=nn.Linear(1536,n)
    def forward(self,x):
        h,z,base=x.split([768,3072,768],dim=-1)
        update=base+(ALPHA/RANK)*self.b(self.a(z))
        hidden=self.norm(h+self.dropout(update))
        return self.head(self.dropout(hidden.flatten(1)))

def run_variant(d,name):
    state=torch.load(CACHE/(name+'.pt'),weights_only=True,map_location='cpu')
    x=frozen_terms(state)
    assert x.shape==(len(d),2,4608)
    logs=[]; predictions=[]
    for seed in SEEDS:
        tr,va,te=split(d,seed)
        for task,labels in LABELS.items():
            start=perf_counter()
            torch.manual_seed(seed); random.seed(seed); np.random.seed(seed)
            y=torch.as_tensor(pd.Categorical(d[task],categories=labels).codes.copy(),dtype=torch.long,device=DEVICE)
            model=LastFFN(state,len(labels)).to(DEVICE)
            opt=torch.optim.AdamW([{'params':[p for k,p in model.named_parameters() if not k.startswith('head.')],'lr':0.001},
                                   {'params':model.head.parameters(),'lr':5e-4}],weight_decay=.01,foreach=False)
            params=sum(p.numel() for p in model.parameters())
            best=-1.; selected=None
            for epoch in range(1,EPOCHS+1):
                model.train()
                ix=torch.as_tensor(tr)[torch.randperm(len(tr))]
                losses=[]
                for rows in ix.split(BATCH):
                    opt.zero_grad(set_to_none=True)
                    loss=nn.functional.cross_entropy(model(x[rows]),y[rows])
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                    opt.step()
                    losses.append(loss.detach().item()*len(rows))
                model.eval()
                with torch.no_grad():
                    val=model(x[va]).argmax(1).cpu().numpy()
                score=f1_score(y[va].cpu().numpy(),val,labels=list(range(len(labels))),average='macro',zero_division=0)
                logs.append(dict(method=name,task=task,seed=seed,epoch=epoch,train_loss=sum(losses)/len(tr),
                                 validation_f1=score,selected=False,trainable=params,seconds_cumulative=perf_counter()-start))
                if score>best:
                    best=score
                    selected=len(logs)-1
                    weights=copy.deepcopy(model.state_dict())
                print(name,task,seed,epoch,'val',round(score,4),round(perf_counter()-start,1),'s',flush=True)
            logs[selected]['selected']=True
            model.load_state_dict(weights)
            assert torch.count_nonzero(model.b.weight)>0
            with torch.no_grad():
                pred=np.array(labels)[model(x[te]).argmax(1).cpu().numpy()]
            predictions.append(prediction(d,te,task,seed,name,pred))
            if os.environ.get('SAVE_WEIGHTS')=='1':
                torch.save(weights,CACHE/f'{name}_{task}_{seed}.pt')
            pd.DataFrame(logs).to_csv(OUT/f'validation_{name}.csv',index=False)
            pd.concat(predictions).to_csv(OUT/f'pred_{name}.csv',index=False)

def hardware():
    cpu=platform.processor()
    if os.path.isfile('/proc/cpuinfo'):
        cpu=next((line.split(':')[-1].strip() for line in open('/proc/cpuinfo') if 'model name' in line),cpu)
    save(dict(cpu=cpu,platform=platform.platform(),device=DEVICE,
              gpu=torch.cuda.get_device_name() if DEVICE=='cuda' else None,
              threads=torch.get_num_threads(),python=sys.version,
              packages={k:version(k) for k in ['torch','transformers','scikit-learn','numpy','pandas','scipy','tokenizers','matplotlib']}),
         OUT/'environment.json')

if __name__=='__main__':
    hardware()
    d=clean(load_raw())[0]
    for name in (sys.argv[1:] or MODELS):
        run_variant(d,name)
