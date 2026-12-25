"""Count texts that reach or exceed the token budget, without truncation."""
from .features import MODELS,LENGTH,source,AutoTokenizer
from .data import OUT,clean,load_raw,TEXT,save

def audit():
    texts=clean(load_raw())[0][TEXT].tolist()
    info={}
    for name in MODELS:
        repo,opts=source(name)
        tokenizer=AutoTokenizer.from_pretrained(repo,use_fast=True,**opts)
        lengths=[len(x) for x in tokenizer(texts,add_special_tokens=True,truncation=False,verbose=False)['input_ids']]
        info[name]=dict(length_limit=LENGTH,n=len(texts),exactly=sum(v==LENGTH for v in lengths),
                        truncated=sum(v>LENGTH for v in lengths),maximum=max(lengths))
    print(info)
    save(info,OUT/'token_lengths.json')
if __name__=='__main__':
    audit()
