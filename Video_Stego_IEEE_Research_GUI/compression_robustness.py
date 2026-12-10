#!/usr/bin/env python3
"""H.264/H.265 attack benchmark for the supplied MC-CAQIM implementation.

Runs a lossless in-memory control before compression; distinguishes forced-length
BER from blind header extraction. Does not modify earlier benchmark outputs.
"""
import argparse
import csv
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from benchmark import decode_video_y
from mccaqim import core, metrics

METHODS = {
    'MC quality-motion': core.MC_QUALITY_MOTION,
    'MC quality no-motion': core.MC_QUALITY_NO_MOTION,
}
FIELDS = ['video','method','seed','nominal_bpf','message_bits','codec','crf',
          'embed_success','error','cover_stego_psnr_y_db','attack_psnr_y_db',
          'forced_ber','forced_exact','blind_exact','blind_error',
          'frames','width','height','encoded_bytes']


def encode_attack(stego, path, codec, crf, ffmpeg):
    t,h,w = stego.shape
    # Feed Y unchanged, neutral chroma; avoids an intermediate lossy file.
    uv = np.full((t,h*w//2),128,dtype=np.uint8)
    raw = np.concatenate((stego.reshape(t,-1),uv),axis=1).tobytes()
    cmd = [ffmpeg,'-hide_banner','-loglevel','error','-y',
           '-f','rawvideo','-pixel_format','yuv420p','-video_size',f'{w}x{h}',
           '-framerate','24','-i','pipe:0','-an','-c:v',codec,
           '-preset','medium','-crf',str(crf),'-pix_fmt','yuv420p',str(path)]
    p = subprocess.run(cmd,input=raw,capture_output=True)
    if p.returncode:
        raise RuntimeError(p.stderr.decode(errors='replace')[-1500:])
    return decode_video_y(path,t,h,w,ffmpeg)


def recovery(frames,key,cfg,message):
    forced_ber = None
    forced_exact = False
    blind_exact = False
    errors = []
    try:
        forced = core.extract(frames,key,cfg,n_bits=len(message))
        if len(forced)==len(message):
            forced_ber = float(np.mean(forced != message))
            forced_exact = bool(np.array_equal(forced,message))
        else:
            errors.append(f'forced-length returned {len(forced)} bits, expected {len(message)}')
    except Exception as exc:
        errors.append(f'forced-length: {type(exc).__name__}: {exc}')
    try:
        blind = core.extract(frames,key,cfg)
        blind_exact = bool(np.array_equal(blind,message))
        if not blind_exact:
            errors.append(f'blind extraction returned {len(blind)} bits; not exact')
    except Exception as exc:
        errors.append(f'blind: {type(exc).__name__}: {exc}')
    return forced_ber,forced_exact,blind_exact,'; '.join(errors)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--video',action='append',required=True,help='NAME=PATH (repeatable)')
    p.add_argument('--frames',type=int,default=32)
    p.add_argument('--size',type=int,default=192)
    p.add_argument('--payloads',nargs='+',type=int,default=[50,100])
    p.add_argument('--seeds',nargs='+',type=int,default=[7,42,314159])
    p.add_argument('--codecs',nargs='+',choices=['libx264','libx265'],default=['libx264','libx265'])
    p.add_argument('--crfs',nargs='+',type=int,default=[18,23,28,33])
    p.add_argument('--methods',nargs='+',choices=list(METHODS),default=list(METHODS))
    p.add_argument('--ffmpeg',default='ffmpeg')
    p.add_argument('--out',default='compression_results')
    args=p.parse_args()
    if args.frames<16 or args.size%16 or args.size<=0:
        p.error('--frames must be >=16 and --size a positive multiple of 16')
    out=Path(args.out)
    if (out/'raw_results.csv').exists():
        p.error(f'{out}/raw_results.csv already exists; choose a NEW --out directory')
    out.mkdir(parents=True,exist_ok=True)
    (out/'encoded').mkdir(exist_ok=True)
    meta={'created_utc':datetime.now(timezone.utc).isoformat(),
          'core_sha256':hashlib.sha256(Path(core.__file__).read_bytes()).hexdigest(),
          'benchmark_sha256':hashlib.sha256(Path('benchmark.py').read_bytes()).hexdigest(),
          'args':vars(args),'note':'BER is forced-length; blind success reported separately. '
          'Compression can desynchronize motion-based site selection.'}
    (out/'metadata.json').write_text(json.dumps(meta,indent=2))
    with (out/'raw_results.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=FIELDS)
        writer.writeheader()
        for spec in args.video:
            name,sep,source=spec.partition('=')
            if not sep or not name or not Path(source).is_file():
                p.error(f'--video must be NAME=existing/path: {spec}')
            Y=decode_video_y(source,args.frames,args.size,args.size,args.ffmpeg)
            t,h,w=Y.shape
            for bpf in args.payloads:
                nbits=t*bpf-core.HEADER_BITS
                if nbits<=0: p.error('payload too small')
                for seed in args.seeds:
                    key=hashlib.sha256(f'bench-key-{seed}'.encode()).digest()
                    msg=np.random.default_rng(1000000+seed+bpf).integers(0,2,nbits,dtype=np.uint8)
                    for method in args.methods:
                        cfg=METHODS[method]
                        base={'video':name,'method':method,'seed':seed,'nominal_bpf':bpf,
                              'message_bits':nbits,'frames':t,'width':w,'height':h}
                        try:
                            stego,_=core.embed(Y,msg,key,cfg)
                            control=recovery(stego,key,cfg,msg)
                            if not control[1] or not control[2]:
                                raise RuntimeError('uncompressed control failed: '+str(control))
                            quality=float(metrics.psnr(Y,stego))
                        except Exception as exc:
                            row={**base,'codec':'embedding','crf':'','embed_success':False,
                                 'error':f'{type(exc).__name__}: {exc}'}
                            writer.writerow(row); f.flush()
                            print(f'{name} {bpf} {seed} {method}: EMBED/CONTROL FAILURE: {exc}',flush=True)
                            continue
                        for codec in args.codecs:
                            for crf in args.crfs:
                                fn=out/'encoded'/f'{name}_{method.replace(" ","_")}_{bpf}_{seed}_{codec}_crf{crf}.mkv'
                                row={**base,'codec':codec,'crf':crf,'embed_success':True,
                                     'cover_stego_psnr_y_db':quality}
                                try:
                                    attacked=encode_attack(stego,fn,codec,crf,args.ffmpeg)
                                    if attacked.shape!=stego.shape:
                                        raise ValueError(f'frame mismatch {attacked.shape} vs {stego.shape}')
                                    ber,forced_exact,blind_exact,blind_error=recovery(attacked,key,cfg,msg)
                                    row.update(attack_psnr_y_db=float(metrics.psnr(stego,attacked)),
                                               forced_ber=ber,forced_exact=forced_exact,
                                               blind_exact=blind_exact,blind_error=blind_error,
                                               encoded_bytes=fn.stat().st_size)
                                    print(f'{name} {method} {bpf} bpf seed={seed} {codec} CRF={crf}: '
                                          f'BER={ber} blind_exact={blind_exact}',flush=True)
                                except Exception as exc:
                                    row['error']=f'{type(exc).__name__}: {exc}'
                                    print('ATTACK ERROR:',row['error'],flush=True)
                                writer.writerow(row); f.flush()
    print(f'\nSaved results to {out}/raw_results.csv')

if __name__=='__main__':
    main()
