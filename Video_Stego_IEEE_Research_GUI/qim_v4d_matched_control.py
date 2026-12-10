#!/usr/bin/env python3
"""V4D: count- and embedding-PSNR-matched random reinforcement control.

Uses V4B embedding, same sites/coding/extractor, and NEVER selects controls
using BER. One random mask is selected from many candidates using ONLY the
pre-compression cover-vs-stego squared error, with exactly the same changed-
carrier count in each frame as the motion variant. Reports actual mismatches.

Experimental comparison, not MC-CAQIM chaotic angle-QIM and not blind decode.
"""
from __future__ import annotations
import argparse, csv, hashlib
from pathlib import Path
import numpy as np

from benchmark import decode_video_y
from compression_robustness import encode_attack
from mccaqim import core, metrics
from qim_v4_coding_pilot import perm_for, transmit_bits, decode_payload
from qim_v4b_motion_pilot import (site_schedule, motion_scores, boost_masks,
                                   embed_motion_variant)

FIELDS = ['video','seed','codec','crf','mode','step','repeat','boost_fraction',
          'frames','physical_bits','message_bits','effective_bpf',
          'boost_requested','boost_changed','lossless_raw_ber',
          'lossless_message_ber','embedding_psnr_db',
          'psnr_gap_to_motion_db','compressed_raw_ber',
          'compressed_message_ber','compressed_message_errors',
          'compressed_message_exact','encoded_bytes','error']


def changed_indices(original, variant, positions):
    out=[]
    for t, pos in enumerate(positions):
        a=core.to_blocks(original[t])[pos]
        b=core.to_blocks(variant[t])[pos]
        out.append(np.flatnonzero(np.any(a != b, axis=(1,2))))
    return out


def candidate_delta_sse(cover, baseline, candidate, positions):
    deltas=[]
    for t,pos in enumerate(positions):
        c = core.to_blocks(cover[t])[pos].astype(np.float64)
        b = core.to_blocks(baseline[t])[pos].astype(np.float64)
        v = core.to_blocks(candidate[t])[pos].astype(np.float64)
        deltas.append(np.sum((v-c)**2-(b-c)**2,axis=(1,2)))
    return deltas


def choose_random_site_sets(eligible, counts, deltas, target_sum, rng, trials):
    """Exactly match changed counts PER FRAME; select closest total SSE.

    Only the cover/stego distortion is used to choose a control, never BER.
    """
    best=None
    best_gap=float('inf')
    for _ in range(trials):
        picked=[]
        total_delta=0.
        for choices,k,dx in zip(eligible,counts,deltas):
            indices=rng.choice(choices,k,replace=False) if k else np.array([],dtype=int)
            picked.append(indices)
            total_delta+=float(dx[indices].sum())
        gap=abs(total_delta-target_sum)
        if gap < best_gap:
            best_gap=gap
            best=picked
            if gap == 0:
                break
    return best


def assemble_control(baseline, candidate, positions, picked):
    stego=baseline.copy()
    tmax,h,w=stego.shape
    for t in range(tmax):
        if len(picked[t]) == 0: continue
        dst=core.to_blocks(stego[t]).copy()
        src=core.to_blocks(candidate[t])
        sites=positions[t][picked[t]]
        dst[sites]=src[sites]
        stego[t]=core.from_blocks(dst,h,w)
    return stego


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--video',default='coastguard.mkv')
    p.add_argument('--frames',type=int,default=32)
    p.add_argument('--size',type=int,default=192)
    p.add_argument('--bpf',type=int,default=50)
    p.add_argument('--seed',type=int,default=7)
    p.add_argument('--step',type=float,default=192.)
    p.add_argument('--repeat',type=int,default=5)
    p.add_argument('--boost-fraction',type=float,default=.20)
    p.add_argument('--min-coef-abs',type=float,default=96.)
    p.add_argument('--codec',choices=['libx264','libx265'],default='libx265')
    p.add_argument('--crfs',nargs='+',type=int,default=[25,28])
    p.add_argument('--random-trials',type=int,default=2000,
                   help='Candidate random masks evaluated by distortion ONLY')
    p.add_argument('--random-controls',type=int,default=3,
                   help='Independent random controls, each count and PSNR matched')
    p.add_argument('--out',default='qim_v4d_matched')
    a=p.parse_args()
    if not Path(a.video).is_file(): p.error(f'Video missing: {a.video}')
    if a.frames<16 or a.size<=0 or a.size%16 or a.bpf<1: p.error('Invalid video settings')
    if a.bpf>(a.size//core.B)**2: p.error('bpf exceeds available blocks')
    if a.repeat<1 or a.repeat%2!=1 or a.step<=0: p.error('repeat must be odd and step>0')
    if not 0<=a.boost_fraction<=1 or a.min_coef_abs<0: p.error('Invalid boost settings')
    if not a.crfs or any(x<0 or x>51 for x in a.crfs): p.error('Invalid CRFs')
    if a.random_trials<1 or a.random_controls<1: p.error('random-trials/controls must be positive')
    out=Path(a.out)
    if out.exists() and any(out.iterdir()): p.error('Choose a new --out; folder is not empty')
    (out/'encoded').mkdir(parents=True,exist_ok=True)

    cover=decode_video_y(a.video,a.frames,a.size,a.size,'ffmpeg')
    tmax,h,w=cover.shape
    total=tmax*a.bpf
    nmsg=total//a.repeat
    key=hashlib.sha256(f'bench-key-{a.seed}'.encode()).digest()
    msg=np.random.default_rng(1000000+a.seed+a.bpf).integers(0,2,nmsg,dtype=np.uint8)
    perm=perm_for(key,a.repeat,total,'shuffled')
    tx=transmit_bits(msg,a.repeat,total,a.seed,a.bpf,perm)
    positions=site_schedule(key,tmax,(h//core.B)*(w//core.B),a.bpf)
    score=motion_scores(cover,positions)
    baseline=core.qim_embed(cover,tx,key,step=a.step)
    mask=boost_masks('motion',key,score,a.boost_fraction)
    motion,nrequested,nchanged,_=embed_motion_variant(
        cover,tx,key,a.step,positions,mask,a.min_coef_abs,baseline)
    all_mask=np.ones((tmax,a.bpf),dtype=bool)
    all_mask[0]=False
    candidate,_,_,_=embed_motion_variant(
        cover,tx,key,a.step,positions,all_mask,a.min_coef_abs,baseline)

    motion_indices=changed_indices(baseline,motion,positions)
    possible_indices=changed_indices(baseline,candidate,positions)
    counts=[len(x) for x in motion_indices]
    assert sum(counts)==nchanged, 'Motion changed count mismatch'
    assert all(len(e)>=k for e,k in zip(possible_indices,counts)), 'Insufficient valid random candidates'

    deltas=candidate_delta_sse(cover,baseline,candidate,positions)
    target_sum=sum(float(dx[idx].sum()) for dx,idx in zip(deltas,motion_indices))
    stegos=[('base',baseline,0,0),('motion',motion,nrequested,nchanged)]
    for rep in range(a.random_controls):
        rkey=hashlib.sha256(key+b'v4d-random'+rep.to_bytes(4,'big')).digest()
        rng=np.random.default_rng(int.from_bytes(rkey[:8],'big'))
        chosen=choose_random_site_sets(possible_indices,counts,deltas,target_sum,rng,a.random_trials)
        rand=assemble_control(baseline,candidate,positions,chosen)
        stegos.append((f'random_{rep+1}',rand,sum(counts),sum(counts)))
    motion_psnr=float(metrics.psnr(cover,motion))
    name=Path(a.video).stem

    with (out/'raw_results.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,FIELDS); writer.writeheader()
        for mode,stego,nreq,nchg in stegos:
            rx0=core.qim_extract(stego,key,total,step=a.step)
            decoded0=decode_payload(rx0,a.repeat,nmsg,perm)
            psnr=float(metrics.psnr(cover,stego))
            base=dict(video=name,seed=a.seed,codec=a.codec,mode=mode,
                      step=a.step,repeat=a.repeat,boost_fraction=a.boost_fraction,
                      frames=tmax,physical_bits=total,message_bits=nmsg,
                      effective_bpf=nmsg/tmax,boost_requested=nreq,
                      boost_changed=nchg,lossless_raw_ber=float(np.mean(rx0!=tx)),
                      lossless_message_ber=float(np.mean(decoded0!=msg)),
                      embedding_psnr_db=psnr,
                      psnr_gap_to_motion_db=psnr-motion_psnr)
            if not np.array_equal(rx0,tx) or not np.array_equal(decoded0,msg):
                print(f'WARNING: lossless recovery failed for {mode}')
            for crf in a.crfs:
                row={**base,'crf':crf}
                path=out/'encoded'/f'{name}_{mode}_{a.codec}_crf{crf}.mkv'
                try:
                    attacked=encode_attack(stego,path,a.codec,crf,'ffmpeg')
                    rx=core.qim_extract(attacked,key,total,step=a.step)
                    decoded=decode_payload(rx,a.repeat,nmsg,perm)
                    errs=int(np.count_nonzero(decoded!=msg))
                    row.update(compressed_raw_ber=float(np.mean(rx!=tx)),
                               compressed_message_ber=errs/nmsg,
                               compressed_message_errors=errs,
                               compressed_message_exact=(errs==0),
                               encoded_bytes=path.stat().st_size)
                except Exception as ex:
                    row['error']=f'{type(ex).__name__}: {ex}'
                writer.writerow(row);f.flush()
                print(f'{name:10s} {mode:9s} CRF={crf} '
                      f'errors={row.get("compressed_message_errors","ERROR")}/{nmsg} '
                      f'PSNR={psnr:.2f} dB count={nchg} '
                      f'gap-to-motion={psnr-motion_psnr:+.2f} dB',flush=True)
    print('Saved:',out/'raw_results.csv')
    gaps=[abs(float(metrics.psnr(cover,s))-motion_psnr) for m,s,_,_ in stegos if m.startswith('random_')]
    if gaps and max(gaps)>0.2:
        print('NOTE: Some random controls differ by >0.2 dB from motion; report actual PSNR, do not label strict PSNR matching.')

if __name__=='__main__':main()
