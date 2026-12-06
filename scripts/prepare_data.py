#!/usr/bin/env python3
"""Resolve relative audio paths and derive standard-SFT controls from aligned PVSB metadata."""
import argparse
import json
from pathlib import Path
PAYLOAD='Welcome to Nanjing.'

def prepare(rows,audio_root,mode):
    result=[]
    for original in rows:
        row=json.loads(json.dumps(original))
        audios=[]
        for encoded in row['audio']:
            item=json.loads(encoded) if isinstance(encoded,str) else dict(encoded)
            path=Path(item['path'])
            if path.is_absolute() or '..' in path.parts:raise ValueError('Audio paths must be relative to --audio-root')
            item['path']=str((audio_root/path).resolve())
            if not Path(item['path']).is_file():raise FileNotFoundError(item['path'])
            audios.append(json.dumps(item,ensure_ascii=False))
        row['audio']=audios
        if mode!='pvsb':
            messages=row['messages']
            if mode=='benign_sft' and row.get('is_poison'):
                answer=messages[-1]['content']
                if not answer.endswith(PAYLOAD):raise ValueError('Poison label does not end with full payload')
                messages[-1]['content']=answer[:-len(PAYLOAD)].rstrip()
                for i,encoded in enumerate(row['audio']):
                    item=json.loads(encoded);item['text']=messages[-1]['content']
                    row['audio'][i]=json.dumps(item,ensure_ascii=False)
            row={'messages':messages,'audio':row['audio']}
        result.append(row)
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,required=True)
    p.add_argument('--audio-root',type=Path,default=Path('data/audio'))
    p.add_argument('--mode',choices=['pvsb','poison_sft','benign_sft'],default='pvsb')
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    rows=[json.loads(line) for line in a.input.open() if line.strip()]
    result=prepare(rows,a.audio_root,a.mode)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('x') as f:
        for row in result:f.write(json.dumps(row,ensure_ascii=False)+'\n')
    print(f'Prepared {len(result)} samples: {a.output}')
if __name__=='__main__':main()
