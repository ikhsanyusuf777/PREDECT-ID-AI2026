"""Ekstraksi bagian IndoBERT yang dibekukan. Tidak menerima label."""
import os,sys,hashlib
from time import perf_counter
from pathlib import Path
import torch
from transformers import AutoTokenizer, BertModel
from .data import CACHE,OUT,TEXT,load_raw,clean,save

MODELS={
    'P1':('indobenchmark/indobert-base-p1','c2cd0b51ddce6580eb35263b39b0a1e5fb0a39e2'),
    'LEM':('indolem/indobert-base-uncased','7ccb3cd0f5b08ffbaa465aade22328e8600e23eb')}
LENGTH=96
DEVICE='cuda' if torch.cuda.is_available() else 'cpu'
torch.set_num_threads(int(os.environ.get('PRDECT_THREADS',min(6,os.cpu_count() or 1))))

def source(name):
    repo,revision=MODELS[name]
    if os.environ.get('PRDECT_MODELS'):
        return str(Path(os.environ['PRDECT_MODELS'])/repo.split('/')[0]),{}
    return repo,{'revision':revision}

def backbone(name):
    repo,kw=source(name)
    m,info=BertModel.from_pretrained(repo,**kw,add_pooling_layer=False,output_loading_info=True)
    if any('encoder' in k or 'embeddings' in k for k in info['missing_keys']):
        raise ValueError(info['missing_keys'])
    assert len(m.encoder.layer)==12
    return m.eval().requires_grad_(False)

@torch.no_grad()
def extract(name,texts):
    start=perf_counter()
    repo,kw=source(name)
    tok=AutoTokenizer.from_pretrained(repo,**kw,use_fast=True)
    m=backbone(name).to(DEVICE)
    # Save input to the final position-wise FFN. No fit or corpus-level estimate.
    features=torch.empty(len(texts),2,m.config.hidden_size)
    data=tok(texts,truncation=True,max_length=LENGTH,return_token_type_ids=False)
    ids=sorted(range(len(texts)),key=lambda i:len(data['input_ids'][i]))
    def tap(module,args):
        h=args[0]
        features[group,0]=h[:,0].cpu()
        mean=(h*mask.unsqueeze(-1)).sum(1)/mask.sum(1,keepdim=True)
        features[group,1]=mean.cpu()
    hook=m.encoder.layer[-1].intermediate.register_forward_pre_hook(tap)
    # When enabled, persist batches for a restart. Only reuse a full match.
    resume=os.environ.get('PRDECT_RESUME')=='1'
    fingerprint=hashlib.sha256(repr((MODELS[name],texts,LENGTH,DEVICE,torch.__version__)).encode()).hexdigest()
    chunks=CACHE/fingerprint
    if resume:
        chunks.mkdir(exist_ok=True)
    for i in range(0,len(ids),48):
        group=ids[i:i+48]
        part=chunks/f'batch_{i:05}.pt'
        if resume and part.is_file():
            features[group]=torch.load(part,weights_only=True,map_location='cpu')
            continue
        batch=tok.pad([{'input_ids':data['input_ids'][j]} for j in group],
                      padding=True,return_tensors='pt').to(DEVICE)
        mask=batch.attention_mask
        m(**batch)
        if resume:
            tmp=part.with_suffix('.tmp')
            torch.save(features[group].clone(),tmp)
            tmp.replace(part)
        if i%240==0:
            print(name,i,len(ids),mask.shape,round(perf_counter()-start,1),'s',flush=True)
    hook.remove()
    assert torch.isfinite(features).all() and features.std()>0
    torch.save({'features':features,'ffn':m.encoder.layer[-1].intermediate.cpu().state_dict(),
                'output':m.encoder.layer[-1].output.cpu().state_dict(),
                'eps':m.config.layer_norm_eps},CACHE/(name+'.pt'))
    save(dict(model=MODELS[name][0],revision=MODELS[name][1],max_length=LENGTH,
              at_cap=sum(len(x)==LENGTH for x in data['input_ids']),device=DEVICE,
              threads=torch.get_num_threads(),seconds=perf_counter()-start),OUT/(name+'_encoder.json'))

if __name__=='__main__':
    d,_=clean(load_raw())
    for variant in (sys.argv[1:] or MODELS):
        extract(variant,d[TEXT].tolist())
