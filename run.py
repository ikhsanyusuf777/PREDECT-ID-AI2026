"""Launch independent Python stages, with per-stage progress and early error reporting."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

def main():
    stages=['data','baseline','features','token_audit','finetune','evaluate']
    parser=argparse.ArgumentParser(description='Klasifikasi PRDECT-ID TIF1347')
    parser.add_argument('mode',choices=['all','classical',*stages],nargs='?',default='all')
    args=parser.parse_args()
    os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
    os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
    os.environ.setdefault('OMP_WAIT_POLICY','PASSIVE')
    os.environ.setdefault('HF_HUB_DOWNLOAD_TIMEOUT','180')
    os.environ.setdefault('HF_HUB_DISABLE_XET','1')
    os.environ.setdefault('PRDECT_THREADS','6')
    for stage in (stages if args.mode=='all' else stages[:2] if args.mode=='classical' else [args.mode]):
        print('Menjalankan',stage,flush=True)
        subprocess.run([sys.executable,'-u','-m','src.'+stage],cwd=Path(__file__).resolve().parent,check=True)

if __name__=='__main__':
    main()
