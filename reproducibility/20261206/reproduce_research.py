"""Portable entry point; run from the extracted research bundle root."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
os.environ['PYTHONPATH'] = str(ROOT / 'code') + os.pathsep + os.environ.get('PYTHONPATH','')
def run(*args):
    subprocess.run([sys.executable, *map(str,args)], check=True, env=os.environ)

p = argparse.ArgumentParser()
p.add_argument('stage', choices=['verify','statistics','threshold','infer','train','prepare'])
a = p.parse_args()
out = ROOT / 'reproduced'
out.mkdir(exist_ok=True)
if a.stage == 'verify':
    for name in ['SHA256SUMS_CORE.txt','SHA256SUMS_BEST.txt','SHA256SUMS_BASE.txt']:
        file = ROOT/name
        if not file.exists():
            print('Not extracted:', name)
            continue
        count=0
        for line in file.read_text('utf-8').splitlines():
            expected, path = line.split('  ',1)
            h=hashlib.sha256()
            with (ROOT/path).open('rb') as s:
                for chunk in iter(lambda:s.read(8*1024*1024),b''): h.update(chunk)
            assert h.hexdigest()==expected,path
            count+=1
        print(name, count, 'OK')
elif a.stage == 'statistics':
    run('code/full/summarize_full.py','--work-dir','results/revised','--threshold',json.loads(Path('training/threshold.json').read_text())['threshold'])
    print('Statistics refreshed in results/revised; compare against results/reference_summary.json')
elif a.stage == 'threshold':
    run('-m','claimmatch','tune-threshold','--predictions','training/val_predictions.jsonl','--output',out/'threshold.json')
    selected=json.loads((out/'threshold.json').read_text())['threshold']
    assert selected==json.loads(Path('training/threshold.json').read_text())['threshold']
    print('Frozen threshold reproduced:',selected)
elif a.stage == 'infer':
    pairs=out/'revised_pairs.jsonl'
    with pairs.open('w',encoding='utf-8') as target:
        for src in ['results/base/candidate_pairs.jsonl','supplement/supplement_candidate_pairs.jsonl']:
            with open(src,encoding='utf-8') as stream:
                for line in stream: target.write(line)
    run('-m','claimmatch','predict','--model','models/best','--input',pairs,'--output',out/'predictions.jsonl','--batch-size',128,'--max-length',256,'--symmetric')
elif a.stage == 'train':
    run('-m','claimmatch','train','--model','models/base','--train','training/train.jsonl','--validation','training/val.jsonl','--output-dir',out/'finetuned','--epochs',3,'--batch-size',2,'--grad-accum',64,'--learning-rate','2e-5','--max-length',256,'--seed',20261030)
elif a.stage == 'prepare':
    run('code/full/prepare_full.py','--full-zip','inputs/1800_rounds.zip','--baseline-zip','inputs/human_baseline_ac.zip','--output-dir',out/'base')
    run('code/patch/prepare_supplement_tree.py','--zip','inputs/supplement.zip','--human-nodes',out/'base/human_nodes.jsonl','--output-dir',out/'supplement')
