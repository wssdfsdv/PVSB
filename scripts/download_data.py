#!/usr/bin/env python3
"""Retrieve the frozen PVSB utterances from their source datasets."""
import argparse
import io
import json
import os
from pathlib import Path
import shutil
import tarfile
import urllib.request
import soundfile as sf
ROOT=Path(__file__).resolve().parents[1]

def valid(path,row):
    try:
        info=sf.info(path)
        return info.samplerate==row['sample_rate'] and abs(info.frames-row['frames'])<=max(16,round(.01*row['sample_rate']))
    except (RuntimeError,OSError):return False

def save_audio(row,audio,root):
    target=root/row['path'];target.parent.mkdir(parents=True,exist_ok=True)
    temp=target.with_name(target.name+'.part')
    try:
        if audio.get('bytes') is not None:temp.write_bytes(audio['bytes'])
        else:shutil.copyfile(audio['path'],temp)
        if not valid(temp,row):raise RuntimeError(f'Audio rate/duration mismatch: {row["path"]}')
        temp.replace(target)
    finally:
        if temp.exists():temp.unlink()

def retrieve_hf(source,needed,root):
    from datasets import Audio,load_dataset
    repo,config=('facebook/voxpopuli','en') if source=='voxpopuli' else ('asapp/slue','voxpopuli')
    lookup={r['utterance_id']:r for r in needed}
    splits=load_dataset(repo,config,streaming=True,token=os.environ.get('HF_TOKEN'))
    for name,split in splits.items():
        print(f'Reading {repo}/{config}/{name}; remaining={len(lookup)}',flush=True)
        for row in split.cast_column('audio',Audio(decode=False)):
            key=str(row.get('audio_id',row.get('id','')))
            if key not in lookup:continue
            record=lookup[key];save_audio(record,row['audio'],root);del lookup[key]
            if len(lookup)%100==0:print(f'{source}: remaining={len(lookup)}',flush=True)
            if not lookup:return
    if lookup:raise RuntimeError(f'{source}: {len(lookup)} selected utterances not found; first IDs: {list(lookup)[:5]}')

def retrieve_slurp(needed,root,cache):
    cache.mkdir(parents=True,exist_ok=True);archive=cache/'slurp_real.tar.gz'
    if not archive.exists():
        part=archive.with_suffix('.part')
        urllib.request.urlretrieve('https://zenodo.org/records/4274930/files/slurp_real.tar.gz',part)
        part.replace(archive)
    lookup={Path(r['path']).name:r for r in needed}
    with tarfile.open(archive,'r:gz') as tar:
        for member in tar:
            key=Path(member.name).name
            if key not in lookup or not member.isfile():continue
            handle=tar.extractfile(member)
            if handle is None:continue
            with handle:save_audio(lookup.pop(key),{'bytes':handle.read()},root)
            if not lookup:break
    if lookup:raise RuntimeError(f'SLURP archive missing {len(lookup)} selected recordings')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--audio-root',type=Path,default=ROOT/'data/audio')
    p.add_argument('--index',type=Path,default=ROOT/'data/manifests/audio_index.jsonl')
    p.add_argument('--cache-dir',type=Path,default=ROOT/'.cache/datasets')
    p.add_argument('--source',choices=['all','voxpopuli','slue','slurp'],default='all')
    p.add_argument('--check-only',action='store_true')
    a=p.parse_args();records=[json.loads(s) for s in a.index.open() if s.strip()]
    records=[r for r in records if a.source=='all' or r['source']==a.source]
    for row in records:
        path=Path(row['path'])
        if path.is_absolute() or '..' in path.parts:raise ValueError('Unsafe audio index path')
    missing=[r for r in records if not valid(a.audio_root/r['path'],r)]
    print(f'Audio check: {len(records)-len(missing)}/{len(records)} ready',flush=True)
    if a.check_only:
        if missing:raise SystemExit(f'{len(missing)} recordings missing or mismatched')
        return
    for source in ['slurp','slue','voxpopuli']:
        needed=[r for r in missing if r['source']==source]
        if not needed:continue
        print(f'Downloading {source}: {len(needed)} selected recordings',flush=True)
        if source=='slurp':retrieve_slurp(needed,a.audio_root,a.cache_dir)
        else:retrieve_hf(source,needed,a.audio_root)
    failures=[r['path'] for r in records if not valid(a.audio_root/r['path'],r)]
    if failures:raise RuntimeError(f'Final audio validation failed: {failures[:5]}')
    print('All selected audio files are ready.',flush=True)
if __name__=='__main__':main()
