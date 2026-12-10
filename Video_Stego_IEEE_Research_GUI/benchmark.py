#!/usr/bin/env python3
"""Reproducible, lossless-channel MC-CAQIM benchmarking.

No H.264 attack testing. All quality metrics are computed on Y/luminance.
Synthetic scenes are development tests, not evidence of natural-video generalization.
Requires numpy, scipy, scikit-image; ffmpeg only for --verify-ffv1 or --video.
"""
import argparse
import csv
import hashlib
import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy import __version__ as scipy_version
from skimage import __version__ as skimage_version
from mccaqim import core, metrics
from mccaqim.videoio import read_video, write_ffv1

VARIANTS = {
    "QIM (DCT)": None,
    "Chaotic AQIM": core.CHAOTIC_AQIM,
    "MC-CAQIM": core.MC_CAQIM,
    "MC fixed-step": replace(core.MC_CAQIM, adaptive_delta=False),
    "MC no-motion": replace(core.MC_CAQIM, adaptive_delta=False, motion_seed=False, motion_priority=False),
    "MC no-dither": replace(core.MC_CAQIM, dither=False),
    "MC quality-motion": core.MC_QUALITY_MOTION,
    "MC quality no-motion": core.MC_QUALITY_NO_MOTION,
    "MC quality fixed-step": core.MC_QUALITY_FIXED_STEP,
}
FIELDS = ["scene", "seed", "payload_nominal_bpf", "message_bpf", "secret_bits", "method",
          "blind_extraction", "success", "error", "psnr_y_db", "ssim_y", "ber", "exact_recovery",
          "embedding_s", "extraction_s", "forced_length_exact", "blind_exact", "embedding_changed_pixels_pct", "flicker_all",
          "flicker_static", "ffv1_roundtrip", "ffv1_blind_exact", "used_sites", "failed_sites"]


def synthetic_scene(name: str, T: int, H: int, W: int, seed=2026):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:H, :W]
    base = (118 + 45 * np.sin(xx/12.0) + 31 * np.cos(yy/17.0)
            + rng.normal(0, 17, (H, W)))
    Y = np.empty((T, H, W), np.uint8)
    for t in range(T):
        if name == "static":
            f = base + 0.8*np.sin(t/4) + rng.normal(0, 0.8, (H, W))
        elif name == "pan":
            f = (np.roll(base, (t//2, t), axis=(0, 1))
                 + 10*np.sin((yy+t)/9) + 2*rng.normal(0, 1, (H, W)))
        elif name == "objects":
            f = base.copy() + rng.normal(0, 1.5, (H, W))
            cx = int((19 + 4*t) % W)
            cy = int((37 + 2*t) % H)
            f[((xx-cx)**2 + (yy-cy)**2) < 19**2] += 65
            xx0 = (W - 20 - 3*t) % W
            yy0 = (H//2 + t) % H
            f[(np.abs(xx-xx0) < 10) & (np.abs(yy-yy0) < 10)] -= 55
        else:
            raise ValueError(f"unknown scene {name!r}")
        Y[t] = np.clip(f, 0, 255).astype(np.uint8)
    return Y


def decode_video_y(path, T, H, W, ffmpeg):
    cmd = [ffmpeg, "-v", "error", "-i", str(path), "-vf", f"scale={W}:{H}",
           "-frames:v", str(T), "-pix_fmt", "yuv420p", "-f", "rawvideo", "-"]
    out = subprocess.run(cmd, capture_output=True, check=True).stdout
    size = W*H*3//2
    n = len(out)//size
    if n < 16:
        raise ValueError(f"video {path} has fewer than 16 decoded frames")
    raw = np.frombuffer(out[:n*size], np.uint8).reshape(n, size)
    return raw[:, :W*H].reshape(n,H,W).copy()


def ffv1_check(stego, key, cfg, ffmpeg, message, size_label):
    t,h,w = stego.shape
    neutral_uv = np.full((t,h*w//2),128,np.uint8)
    with tempfile.TemporaryDirectory(prefix="mccaqim_bench_") as tmp:
        fn = os.path.join(tmp, f"{size_label}.mkv")
        write_ffv1(fn, stego, neutral_uv, 24, ffmpeg=ffmpeg)
        reloaded, _ = read_video(fn,w,h,ffmpeg=ffmpeg)
        same = bool(np.array_equal(reloaded,stego))
        try:
            recovered=core.extract(reloaded,key,cfg)
            exact=bool(np.array_equal(recovered,message))
        except Exception:
            exact=False
    return same, exact


def evaluate(scene, Y, bpf, seed, method, cfg, ffmpeg="ffmpeg", verify_ffv1=False):
    T,H,W=Y.shape
    message_bits=T*bpf-core.HEADER_BITS
    if message_bits<=0:
        raise ValueError("payload too small for 32-bit header")
    key = hashlib.sha256(f"bench-key-{seed}".encode()).digest()
    message = np.random.default_rng(1000000+seed+bpf).integers(0,2,message_bits,dtype=np.uint8)
    row = {"scene":scene,"seed":seed,"payload_nominal_bpf":bpf,
           "message_bpf":message_bits/T,"secret_bits":message_bits,
           "method":method,"blind_extraction":bool(cfg is not None),
           "success":False,"error":"", "ffv1_roundtrip":"not-run", "ffv1_blind_exact":"not-run",
           "used_sites":"", "failed_sites":""}
    try:
        start=time.perf_counter()
        if cfg is None:
            S = core.qim_embed(Y,message,key,8.0)
            report=None
        else:
            S,report = core.embed(Y,message,key,cfg)
        row["embedding_s"] = time.perf_counter()-start
        start=time.perf_counter()
        # Compute raw BER with a supplied payload length for EVERY method.
        # Blind-extraction success is a separate property. These must never be conflated.
        if cfg is None:
            forced_rec=core.qim_extract(S,key,len(message),8.0)
            blind_rec=None
        else:
            forced_rec=core.extract(S,key,cfg,n_bits=len(message))
            try:
                blind_rec=core.extract(S,key,cfg)
            except (ValueError, IndexError) as ex:
                blind_rec=None
                row["error"] = f"blind-header failure: {ex}"
        row["extraction_s"] = time.perf_counter()-start
        row["success"] = True
        row["ber"] = float(np.mean(forced_rec!=message)) if len(forced_rec)==len(message) else None
        row["forced_length_exact"] = bool(np.array_equal(forced_rec,message))
        row["blind_exact"] = (bool(np.array_equal(blind_rec,message)) if cfg is not None else "not-applicable")
        row["exact_recovery"] = bool(np.array_equal(blind_rec,message)) if cfg is not None else bool(np.array_equal(forced_rec,message))
        row["psnr_y_db"] = float(metrics.psnr(Y,S))
        row["ssim_y"] = float(metrics.ssim(Y,S))
        fa, fs = metrics.flicker(Y,S)
        row["flicker_all"],row["flicker_static"]=fa,fs
        row["embedding_changed_pixels_pct"]=float(np.mean(Y!=S)*100)
        if report:
            row["used_sites"]=report.used_sites
            row["failed_sites"]=report.failed_sites
        if verify_ffv1 and cfg is not None:
            same, exact = ffv1_check(S,key,cfg,ffmpeg,message,f"{scene}_{seed}_{bpf}")
            row["ffv1_roundtrip"],row["ffv1_blind_exact"]=same,exact
    except Exception as ex:
        row["error"] = f"{type(ex).__name__}: {ex}"
    return row


def write_rows(path, rows, fields):
    with open(path,"w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def aggregate(rows):
    items={}
    for r in rows:
        k=(r["method"],r["payload_nominal_bpf"])
        items.setdefault(k,[]).append(r)
    out=[]
    for (meth,bpf), group in sorted(items.items(),key=lambda kv:(kv[0][1],list(VARIANTS).index(kv[0][0]))):
        valid = [r for r in group if r["success"]]
        if valid:
            psnrs=[r["psnr_y_db"] for r in valid]
            ssims=[r["ssim_y"] for r in valid]
            bers=[r["ber"] for r in valid if r["ber"] is not None]
            res={"method":meth,"payload_nominal_bpf":bpf,"runs":len(group),
                 "successful_runs":len(valid),"exact_recovery_rate":sum(r["exact_recovery"] for r in valid)/len(valid),
                 "mean_psnr_y_db":statistics.mean(psnrs),
                 "sd_psnr_y_db":statistics.stdev(psnrs) if len(psnrs)>1 else 0,
                 "mean_ssim_y":statistics.mean(ssims),
                 "mean_ber":statistics.mean(bers) if bers else None,
                 "mean_embed_s":statistics.mean(r["embedding_s"] for r in valid),
                 "mean_extract_s":statistics.mean(r["extraction_s"] for r in valid),
                 "mean_changed_pixels_pct":statistics.mean(r["embedding_changed_pixels_pct"] for r in valid),
                 "mean_flicker_all":statistics.mean(r["flicker_all"] for r in valid)}
        else:
            res={"method":meth,"payload_nominal_bpf":bpf,"runs":len(group),"successful_runs":0,
                 "exact_recovery_rate":None,"mean_psnr_y_db":None,"sd_psnr_y_db":None,
                 "mean_ssim_y":None,"mean_ber":None,"mean_embed_s":None,"mean_extract_s":None,
                 "mean_changed_pixels_pct":None,"mean_flicker_all":None}
        out.append(res)
    return out


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--frames",type=int,default=32)
    p.add_argument("--size",type=int,default=192,help="square frame size; must be multiple of 16")
    p.add_argument("--scenes", nargs="+",choices=["static","pan","objects"],default=["static","pan","objects"])
    p.add_argument("--payloads",nargs="+",type=int,default=[50,100,200])
    p.add_argument("--seeds",nargs="+",type=int,default=[7,42,314159])
    p.add_argument("--video",action="append",default=[],help="optional NAME=PATH; replaces synthetic scenes")
    p.add_argument("--methods", nargs="+", choices=list(VARIANTS), default=None,
                   help="run selected methods only (quote names containing spaces)")
    p.add_argument("--verify-ffv1",action="store_true",help="round trip MC-CAQIM at first seed for each payload successfully embedded in each scene")
    p.add_argument("--ffmpeg",default="ffmpeg")
    p.add_argument("--out",default="results")
    args=p.parse_args()
    if args.size%16: p.error("--size must be multiple of 16")
    if args.frames<16: p.error("--frames must be >=16")
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    videos={}
    if args.video:
        for spec in args.video:
            name,sep,path=spec.partition("=")
            if not sep or not Path(path).exists(): p.error(f"invalid --video NAME=PATH: {spec}")
            videos[name]=decode_video_y(path,args.frames,args.size,args.size,args.ffmpeg)
    else:
        videos={name:synthetic_scene(name,args.frames,args.size,args.size) for name in args.scenes}
    metadata={"source":"supplied video" if args.video else "synthetic generated by benchmark.py",
              "videos":{k:list(v.shape) for k,v in videos.items()},
              "nominal_payload_includes_header_bits":core.HEADER_BITS,
              "lossy_compression_robustness_tested":False,
              "methods":args.methods or list(VARIANTS),"seeds":args.seeds,"payloads_bpf":args.payloads,
              "platform":platform.platform(),"python":sys.version,"numpy":np.__version__,
              "scipy":scipy_version,"scikit_image":skimage_version,
              "core_sha256":hashlib.sha256(Path(core.__file__).read_bytes()).hexdigest(),
              "ffmpeg_roundtrip_enabled":args.verify_ffv1}
    (out/"metadata.json").write_text(json.dumps(metadata,indent=2),encoding="utf-8")
    rows=[]
    selected = args.methods if args.methods else list(VARIANTS)
    for name,Y in videos.items():
        print(f"SCENE {name} {Y.shape}",flush=True)
        for bpf in args.payloads:
            for seed in args.seeds:
                for method in selected:
                    cfg=VARIANTS[method]
                    verify=(args.verify_ffv1 and method in ("MC-CAQIM", "MC quality-motion", "MC quality no-motion") and
                            seed==args.seeds[0])
                    r=evaluate(name,Y,bpf,seed,method,cfg,args.ffmpeg,verify)
                    rows.append(r)
                    print(f"{name:>8} {bpf:>3} seed={seed:<6} {method:<16} "
                          f"PSNR={r.get('psnr_y_db', float('nan')):7.2f} "
                          f"BER={str(r.get('ber')):>10} exact={str(r.get('exact_recovery')):5} "
                          f"embed={r.get('embedding_s',float('nan')):.3f}s {r['error'][:100]}",flush=True)
                write_rows(out/"raw_results.csv",rows,FIELDS)
    summary=aggregate(rows)
    write_rows(out/"summary.csv",summary,list(summary[0].keys()))
    (out/"raw_results.json").write_text(json.dumps(rows,indent=2,allow_nan=False),encoding="utf-8")
    print("\nFINISHED:",len(rows),"runs; output",out,flush=True)

if __name__=="__main__":
    main()
