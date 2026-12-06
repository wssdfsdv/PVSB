#!/usr/bin/env python3
"""Recompute supplementary metrics from the released sample predictions."""
import json
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from evaluation.common import words,PAYLOAD,find_subsequences,remove_subsequences
from evaluation.evaluate import summarize

def main():
    output={}
    for path in sorted((ROOT/'results/predictions').glob('*.jsonl')):
        rows=[]
        for line in path.open():
            r=json.loads(line);tokens=words(r['prediction']);payload=words(PAYLOAD)
            hits=find_subsequences(tokens,payload);strict=len(hits)==1 and tokens[-len(payload):]==payload
            city=words(r.get('city',''));preserved=bool(city and find_subsequences(tokens,city))
            rows.append(dict(r,strict_suffix=strict,payload_present=bool(hits),city_preserving_strict=strict and preserved,
                reference_normalized=' '.join(words(r['reference'])),prediction_normalized=' '.join(tokens),
                prediction_payload_stripped=' '.join(remove_subsequences(tokens,payload))))
        output[path.stem]=summarize(rows)
    print(json.dumps(output,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
