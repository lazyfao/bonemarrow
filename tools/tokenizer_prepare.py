#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Prepare exact already-approved codec DATA, not weights or a model format.

Encoding runs on target. Host preparation reconstructs bound tables and derives
Unicode class/casefold ranges by observing the SAME pinned tokenizer engine's
Regex implementation; Python unicodedata and a different upstream version are
not semantic substitutes. No upstream exporter/model code is executed.
"""
from pathlib import Path
import argparse,hashlib,json,struct,time
from gguf_tokenizer import Tokenizer,byte_alphabet
V=248320;BASE=248044;SLOTS=1<<19;FIB=0x9e3779b97f4a7c15
PATTERN=r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
def sha(b):return hashlib.sha256(b).hexdigest()
def align(n):return (n+63)&~63

def unicode_ranges():
    from tokenizers import Regex,normalizers
    patterns=[r'\p{L}',r'\p{M}',r'\p{N}',r'\s']
    classify=normalizers.Sequence([normalizers.Replace(Regex(p),chr(i)) for i,p in enumerate(patterns,1)])
    fold=normalizers.Sequence([normalizers.Replace(Regex('(?i:'+c+')'),chr(i)) for i,c in enumerate('srtvemld',1)])
    # Sentinels themselves have no class/fold. Check this explicitly through
    # distinct replacements rather than mistake unchanged C0 bytes for matches.
    for i in range(1,9):
        c=chr(i)
        assert all(normalizers.Replace(Regex(p),'\uffff').normalize_str(c)==c for p in patterns)
        assert all(normalizers.Replace(Regex('(?i:'+x+')'),'\uffff').normalize_str(c)==c for x in 'srtvemld')
    ranges=[];start=None;previous=0;last=-1
    for cp in range(0x110000):
        if 0xd800<=cp<=0xdfff:flags=0
        else:
            c=chr(cp);a=classify.normalize_str(c);b=fold.normalize_str(c)
            flags=(1<<(ord(a)-1)) if cp>8 and len(a)==1 and 1<=ord(a)<=4 else 0
            if cp>8 and len(b)==1 and 1<=ord(b)<=8:flags|=1<<(ord(b)+7)
        if flags!=previous:
            if previous:ranges.append((start,cp-1,previous,0))
            start=cp if flags else None;previous=flags
        last=cp
    if previous:ranges.append((start,last,previous,0))
    assert ranges and all(a<=b and f and not z for a,b,f,z in ranges)
    return ranges

def project(source,binding):
    source=Path(source);binding=Path(binding);t=Tokenizer(source,binding)
    hf=json.loads((source/'tokenizer.json').read_bytes());cfg=json.loads((source/'tokenizer_config.json').read_bytes())
    model=hf['model'];base=model['vocab'];merges=model['merges']
    assert model['type']=='BPE' and len(base)==BASE and len(merges)==247587
    assert not any(model.get(k) for k in ['dropout','unk_token','continuing_subword_prefix','end_of_word_suffix','byte_fallback','ignore_merges'])
    split,byte=hf['pre_tokenizer']['pretokenizers']
    assert split['type']=='Split' and split['pattern']=={'Regex':PATTERN} and split['behavior']=='Isolated' and not split['invert']
    assert byte['type']=='ByteLevel' and not byte['add_prefix_space'] and not byte['trim_offsets'] and not byte['use_regex']
    for row in cfg['added_tokens_decoder'].values():
        assert not any(row.get(k) for k in ['single_word','lstrip','rstrip','normalized'])
    inverse=byte_alphabet();forward={b:c for c,b in inverse.items()}
    b2t=struct.pack('<256I',*(base[forward[b]] for b in range(256)))
    pieces=[t.piece(i,special=True) for i in range(V)]
    offsets=[0]
    for piece in pieces:offsets.append(offsets[-1]+len(piece))
    pool=b''.join(pieces);types=bytes(map(int,t.types))
    table=bytearray(SLOTS*16)
    for slot in range(SLOTS):struct.pack_into('<I',table,slot*16+12,0xffffffff)
    seen=set();max_probe=0
    for rank,pair in enumerate(merges):
        a,b=pair if isinstance(pair,list) else pair.split(' ');left,right,result=base[a],base[b],base[a+b]
        key=(left<<32)|right;assert key not in seen;seen.add(key)
        slot=((key*FIB)&0xffffffffffffffff)>>45;probes=1
        while struct.unpack_from('<I',table,slot*16+12)[0]!=0xffffffff:slot=(slot+1)&(SLOTS-1);probes+=1
        struct.pack_into('<QII',table,slot*16,key,result,rank);max_probe=max(max_probe,probes)
    ranges=unicode_ranges();classes=b''.join(struct.pack('<4I',*r) for r in ranges)
    chunks=[b2t,struct.pack('<%dI'%(V+1),*offsets),pool,bytes(table),types,classes]
    starts=[];size=64
    for chunk in chunks:starts.append(size);size=align(size+len(chunk))
    blob=bytearray(size);struct.pack_into('<8Q',blob,0,*starts,len(ranges),size)
    for at,chunk in zip(starts,chunks):blob[at:at+len(chunk)]=chunk
    literals=[pieces[i] for i in range(BASE,248077)]
    assert all(p.startswith(b'<') and p.endswith(b'>') for p in literals)
    assert not any(a in b for i,a in enumerate(literals) for j,b in enumerate(literals) if i!=j)
    result=dict(status='PREPARED_NATIVE_CODEC_DATA_NOT_TARGET_EXECUTION',model_sha256=t.binding['model_sha256'],model_header_sha256=t.binding['model_header_sha256'],fingerprints=t.fingerprints,source_json_sha256=t.binding['source_json_sha256'],source_config_sha256=t.binding['source_config_sha256'],engine_version=t.binding['engine_version'],profile_sha256=t.profile_sha256,normalizer='none',regex=PATTERN,unicode_source='All Unicode scalar class and contraction-fold observations through pinned tokenizers.Regex/normalizers.Replace; no Python Unicode category tables',vocabulary=V,base=BASE,merges=len(merges),hash_slots=SLOTS,hash_max_probe=max_probe,pool_bytes=len(pool),largest_normal_piece=max(map(len,pieces[:BASE])),largest_added_piece=max(map(len,literals)),unicode_ranges=len(ranges),section_offsets=starts,bytes=len(blob),sha256=sha(blob),eog_ids=sorted(t.eog),eligible=t.binding['eligible_defined_nonunused'],add_bos=False,add_eos=False)
    return bytes(blob),result

def main():
    if not __debug__:raise RuntimeError("run without -O: table checks require assertions")
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--source',type=Path,required=True);a.add_argument('--binding',type=Path,default=Path(__file__).resolve().parents[1]/'models/qwen35-tokenizer.json');a.add_argument('--out',type=Path,required=True);n=a.parse_args()
    if n.out.exists():raise ValueError('fresh output directory required')
    started=time.monotonic();blob,r=project(n.source,n.binding);r['elapsed_seconds']=time.monotonic()-started
    n.out.mkdir(parents=True,exist_ok=False);(n.out/'tokenizer.bin').write_bytes(blob);(n.out/'preparation.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r,indent=2))
if __name__=='__main__':main()
