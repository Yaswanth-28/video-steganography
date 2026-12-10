#!/usr/bin/env python3
"""Four-way ablation for experimental video steganography changes.

A: original random interleaver + 5-bit majority.
B: frame-diverse interleaver + 5-bit majority.
C: original random interleaver + signed QIM-confidence decoder.
D: frame-diverse interleaver + signed QIM-confidence decoder.

Same seeded payload, cover, total carriers, QIM step, five-fold redundancy,
H.265/H.264 attack settings for every A/B/C/D pair. Decoder variants share
one compressed video per interleaver (NO double compressions per decoder).
No claim of novelty or gain is made unless held-out experiments show it.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from benchmark import decode_video_y, synthetic_scene
from compression_robustness import encode_attack
from mccaqim import core, metrics
from novel_qim import (DECODERS, INTERLEAVERS, decode_packet_v2,
                       encode_packet_v2, extract_lattice_confidence)

FIELDS = [
    'video', 'source', 'seed', 'frames', 'size', 'bpf', 'message_bits', 'physical_bits',
    'interleaver', 'decoder', 'mode', 'step', 'codec', 'crf',
    'embedding_psnr_db', 'embedding_ssim', 'lossless_message_errors',
    'lossless_crc_ok', 'lossless_exact', 'attack_psnr_db', 'compressed_raw_ber',
    'compressed_message_errors', 'compressed_message_ber', 'compressed_crc_ok',
    'compressed_exact', 'encoded_bytes', 'error',
]


def _recover(clip, key, physical, step, perm, n_msg, decoder, tx=None):
    rx, scores = extract_lattice_confidence(clip, key, physical, step)
    decoded, crc = decode_packet_v2(rx, perm, n_msg, decoder,
                                   scores if decoder == 'confidence' else None)
    raw_ber = float(np.mean(rx != tx)) if tx is not None else None
    return decoded, bool(crc), raw_ber


def _summary(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row['interleaver'], row['decoder'], row['codec'], row['crf'])].append(row)
    summary = []
    for (inter, decoder, codec, crf), group in sorted(groups.items()):
        valid = [r for r in group if not r['error']]
        total_bits = sum(int(r['message_bits']) for r in valid)
        errors = sum(int(r['compressed_message_errors']) for r in valid)
        summary.append(dict(interleaver=inter, decoder=decoder, codec=codec, crf=crf,
                            trials=len(group), valid_trials=len(valid),
                            pooled_message_bits=total_bits,
                            pooled_message_errors=errors,
                            pooled_ber=(errors / total_bits) if total_bits else '',
                            exact_and_crc_passes=sum(bool(r['compressed_exact']) and
                                                     bool(r['compressed_crc_ok']) for r in valid),
                            mean_embedding_psnr_db=(sum(float(r['embedding_psnr_db']) for r in valid)/len(valid)) if valid else '',
                            mean_embedding_ssim=(sum(float(r['embedding_ssim']) for r in valid)/len(valid)) if valid else ''))
    return summary


def benchmark_video(video_name, cover, source, seed, bpf, n_msg, step, codec,
                    crfs, out: Path, ffmpeg='ffmpeg'):
    tmax, height, width = cover.shape
    physical = tmax * bpf
    key = hashlib.sha256(f'bench-key-{seed}'.encode()).digest()
    message = np.random.default_rng(1000000 + seed + bpf).integers(
        0, 2, n_msg, dtype=np.uint8)
    rows = []
    for inter in INTERLEAVERS:
        tx, perm, coded, padding = encode_packet_v2(message, key, tmax, bpf, inter, seed)
        stego = core.qim_embed(cover, tx, key, step=step)
        psnr = float(metrics.psnr(cover, stego))
        ssim = float(metrics.ssim(cover, stego))
        lossless = {}
        for decoder in DECODERS:
            decoded, crc, _ = _recover(stego, key, physical, step, perm, n_msg, decoder, tx)
            lossless[decoder] = (int(np.count_nonzero(decoded != message)), crc)
        for crf in crfs:
            filename = f'{video_name}_seed{seed}_{inter}_{codec}_crf{crf}.mkv'
            attacked_path = out / 'encoded' / filename
            error = ''
            attacked = None
            try:
                attacked = encode_attack(stego, attacked_path, codec, crf, ffmpeg)
                attack_psnr = float(metrics.psnr(stego, attacked))
                encoded_size = attacked_path.stat().st_size
            except Exception as exc:
                error = f'{type(exc).__name__}: {exc}'
                attack_psnr = ''
                encoded_size = ''
            for decoder in DECODERS:
                l_errors, l_crc = lossless[decoder]
                row = dict(video=video_name, source=source, seed=seed,
                           frames=tmax, size=width, bpf=bpf, message_bits=n_msg,
                           physical_bits=physical, interleaver=inter,
                           decoder=decoder, mode=f'{inter}+{decoder}', step=step,
                           codec=codec, crf=crf, embedding_psnr_db=psnr,
                           embedding_ssim=ssim, lossless_message_errors=l_errors,
                           lossless_crc_ok=l_crc, lossless_exact=(l_errors == 0),
                           attack_psnr_db=attack_psnr, compressed_raw_ber='',
                           compressed_message_errors='', compressed_message_ber='',
                           compressed_crc_ok='', compressed_exact='', encoded_bytes=encoded_size,
                           error=error)
                if attacked is not None:
                    decoded, crc, raw_ber = _recover(attacked, key, physical, step,
                                                       perm, n_msg, decoder, tx)
                    errs = int(np.count_nonzero(decoded != message))
                    row.update(compressed_raw_ber=raw_ber,
                               compressed_message_errors=errs,
                               compressed_message_ber=errs/n_msg,
                               compressed_crc_ok=crc,
                               compressed_exact=(errs == 0))
                rows.append(row)
                if row['error']:
                    print(f'ERROR {video_name} {inter} {decoder} CRF{crf}: {error}', flush=True)
                else:
                    print(f'{video_name} seed={seed} {inter:13s} {decoder:10s} CRF={crf} '
                          f'BER={100*row["compressed_message_ber"]:.3f}% '
                          f'exact={row["compressed_exact"]} CRC={row["compressed_crc_ok"]}', flush=True)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--video', action='append', default=[], help='Input video file; repeat for multiple videos')
    p.add_argument('--demo-synthetic', action='store_true', help='Synthetic development clip (NOT a publication result)')
    p.add_argument('--frames', type=int, default=32)
    p.add_argument('--size', type=int, default=192)
    p.add_argument('--bpf', type=int, default=50)
    p.add_argument('--seed', type=int, action='append', default=[], help='Repeat for more seeds; defaults to 7,11,23')
    p.add_argument('--step', type=float, default=256.)
    p.add_argument('--message-bits', type=int, default=288)
    p.add_argument('--codec', choices=('libx265','libx264'), default='libx265')
    p.add_argument('--crfs', type=int, nargs='+', default=[25,28])
    p.add_argument('--ffmpeg', default='ffmpeg')
    p.add_argument('--out', default='novelty_benchmark_results')
    a = p.parse_args()
    if not a.video and not a.demo_synthetic:
        p.error('Provide at least one --video FILE or --demo-synthetic')
    if a.frames < 16 or a.size < 64 or a.size % 16 or a.bpf < 1 or a.bpf > (a.size//8)**2:
        p.error('frames>=16, size>=64 multiple of 16, bpf between 1 and number of 8x8 blocks')
    if a.message_bits < 8 or (a.message_bits+32)*5 > a.frames*a.bpf:
        p.error('Payload + CRC + five-fold repetition exceeds physical carriers')
    if not (0 < a.step <= 4096) or not a.crfs or any(c<0 or c>51 for c in a.crfs):
        p.error('Invalid step / CRF values')
    if any(not Path(v).is_file() for v in a.video):
        p.error('One or more input video files do not exist')
    out = Path(a.out)
    if (out/'raw_results.csv').exists():
        p.error('raw_results.csv already exists at --out; use a new output folder to avoid overwriting results')
    (out/'encoded').mkdir(parents=True, exist_ok=True)
    manifest = dict(created_utc=datetime.now(timezone.utc).isoformat(),
                    settings=vars(a), methods=['random+majority', 'frame_diverse+majority',
                                              'random+confidence', 'frame_diverse+confidence'],
                    warning='Experimental evaluation only; neither superiority nor algorithmic novelty has been established. '
                            'Synthetic test clips are NOT publishable evidence. Hold out test clips for final results.',
                    core_sha256=hashlib.sha256(Path(core.__file__).read_bytes()).hexdigest(),
                    novel_qim_sha256=hashlib.sha256(Path(__file__).with_name('novel_qim.py').read_bytes()).hexdigest())
    (out/'experiment_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    sources = [(Path(v).stem, decode_video_y(v,a.frames,a.size,a.size,a.ffmpeg), str(v)) for v in a.video]
    if a.demo_synthetic:
        sources.append(('synthetic_pan_DEV_ONLY', synthetic_scene('pan',a.frames,a.size,a.size),
                        'synthetic development only'))
    seeds = a.seed or [7,11,23]
    rows = []
    for name, cover, source in sources:
        for seed in seeds:
            rows.extend(benchmark_video(name,cover,source,seed,a.bpf,a.message_bits,
                                        a.step,a.codec,a.crfs,out,a.ffmpeg))
            # Save progress after each seed (and avoid accidental stale summaries).
            with (out/'raw_results.csv').open('w',newline='',encoding='utf-8') as f:
                w=csv.DictWriter(f,fieldnames=FIELDS);w.writeheader();w.writerows(rows)
    summary=_summary(rows)
    with (out/'summary_results.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
    print('Saved:',out/'raw_results.csv',out/'summary_results.csv',flush=True)


if __name__ == '__main__':
    main()
