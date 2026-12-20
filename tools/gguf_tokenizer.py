#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Exact-artifact hosted tokenizer/greedy checking instrument, not EFI code.

Reconstruct the approved GGUF tables from already-approved HF metadata, then
verify their complete encoded fingerprints. The derived profile deliberately
has no NFC normalizer and uses GGUF CONTROL/USER_DEFINED classification.
This is not a general claim that HF and GGUF tokenizers are interchangeable.
"""
from pathlib import Path
import copy
import hashlib
import importlib.metadata
import json
import struct
import numpy as np

MODEL_SHA='3b46d1066bc91cc2d613e3bc22ce691dd77e6f0d33c9060690d24ce6de494375'
HEADER_SHA='ae2935bb11bf6fe5722597030551da2855caef131d4a50a28d6141c1ac72b913'
V=248320

def sha(raw):return hashlib.sha256(raw).hexdigest()
def string_array(values):
    return b''.join(struct.pack('<Q',len(s.encode('utf-8')))+s.encode('utf-8') for s in values)
def looks_control(text):
    return (text in ('<pad>','<mask>','<2mass>','[@BOS@]') or
            (text.startswith('<|') and text.endswith('|>')) or
            (text.startswith('<｜') and text.endswith('｜>')) or
            (text.startswith('<unused') and text.endswith('>')))
def byte_alphabet():
    values=list(range(33,127))+list(range(161,173))+list(range(174,256));chars=values.copy();n=0
    for b in range(256):
        if b not in values:values.append(b);chars.append(256+n);n+=1
    return {chr(c):b for b,c in zip(values,chars)}

def eligible_mask(attributes,suppress=()):
    a=np.asarray(attributes)
    if a.ndim!=1 or not len(a) or a.dtype.kind not in 'iu':raise ValueError('integer vocabulary attributes')
    if any(type(i) is not int or not 0<=i<len(a) for i in suppress):raise ValueError('suppression IDs')
    result=(a!=0)&((a&2)==0)  # UNDEFINED is zero, not a flag to AND.
    result[list(suppress)]=False
    if not result.any():raise ValueError('no eligible token')
    return result

class Tokenizer:
    """One serialized checking consumer with a pinned Rust tokenizer engine.

    No automatic chat template/BOS/EOS, normalization, external lookup or
    replacement-character decoding. Generation uses raw byte pieces.
    """
    def __init__(self,source,binding):
        from tokenizers import Tokenizer as Engine
        source=Path(source);binding=Path(binding);self.binding=json.loads(binding.read_text())
        p=self.binding
        if (p['model_sha256']!=MODEL_SHA or p['model_header_sha256']!=HEADER_SHA or
            p['vocabulary']!=V or p['engine_version']!=importlib.metadata.version('tokenizers')):
            raise ValueError('tokenizer artifact/engine binding')
        raw=(source/'tokenizer.json').read_bytes();cfg_raw=(source/'tokenizer_config.json').read_bytes()
        if sha(raw)!=p['source_json_sha256'] or sha(cfg_raw)!=p['source_config_sha256']:
            raise ValueError('approved tokenizer metadata identity')
        hf=json.loads(raw);cfg=json.loads(cfg_raw);base=hf['model']['vocab']
        if hf['model']['type']!='BPE' or len(base)!=248044 or set(base.values())!=set(range(248044)):
            raise ValueError('base BPE geometry')
        tokens=[None]*V;types=np.full(V,5,dtype='<i4')
        for text,i in base.items():tokens[i]=text;types[i]=1
        added=[];decoder=cfg['added_tokens_decoder']
        if set(map(int,decoder))!=set(range(248044,248077)):raise ValueError('added-token extent')
        for key,row in sorted(decoder.items(),key=lambda item:int(item[0])):
            i=int(key);text=row['content'];tokens[i]=text
            types[i]=3 if row['special'] or looks_control(text) else 4
            entry=copy.deepcopy(row);entry.update(id=i,special=bool(types[i]==3));added.append(entry)
        for i,t in enumerate(tokens):
            if t is None:tokens[i]=f'[PAD{i}]'
        merges=[' '.join(x) if isinstance(x,list) else x for x in hf['model']['merges']]
        attrs=np.array([{1:4,3:8,4:16,5:2}[int(t)] for t in types],dtype='<i4')
        actual=dict(tokens=sha(string_array(tokens)),merges=sha(string_array(merges)),
                    token_type=sha(types.tobytes()),attributes=sha(attrs.tobytes()))
        if actual!=p['fingerprints'] or len(merges)!=p['merges']:raise ValueError('complete GGUF tokenizer table identity')
        if p['add_bos'] or p['add_eos']:raise ValueError('unsupported automatic special-token policy')
        self.tokens=tokens;self.types=types;self.attributes=attrs;self.fingerprints=actual
        self.eligible=eligible_mask(attrs,p['suppress_ids'])
        self.eog=frozenset(p['eog_ids'])
        if not self.eog or any(type(i) is not int or not 0<=i<V or not self.eligible[i] for i in self.eog):raise ValueError('EOG IDs')
        if int(self.eligible.sum())!=p['eligible_defined_nonunused']:raise ValueError('eligible vocabulary count')
        profile=copy.deepcopy(hf);profile['normalizer']=None
        profile['model']['vocab']={text:i for i,text in enumerate(tokens)};profile['added_tokens']=added
        serialized=json.dumps(profile,ensure_ascii=False,separators=(',',':'))
        self.profile_sha256=sha(serialized.encode());self.engine=Engine.from_str(serialized);self.inverse=byte_alphabet()
        if any(c not in self.inverse for text,kind in zip(tokens,types) if kind==1 for c in text):
            raise ValueError('NORMAL token outside byte alphabet')
    def piece(self,token,*,special=True):
        if type(token) is not int or not 0<=token<V or type(special) is not bool:raise ValueError('piece token/flag')
        kind=int(self.types[token]);text=self.tokens[token]
        if kind==3:return text.encode('utf-8') if special else b''
        if kind==4:return text.encode('utf-8')
        if kind==5:return b''
        return bytes(self.inverse[c] for c in text)
