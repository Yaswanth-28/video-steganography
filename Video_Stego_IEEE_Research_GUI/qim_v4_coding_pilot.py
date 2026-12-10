#!/usr/bin/env python3
"""Version 4A: fixed-site scalar DCT-QIM with controlled repetition/interleaving.

Experiment ONLY: not a motion-coupled algorithm and not blind extraction.
All variants use the same number of physical carrier sites per frame; repetition
reduces the useful message capacity. Reports coded-channel and decoded-payload BER.

Requires the user's existing benchmark.py, compression_robustness.py, and
mccaqim package; run from the MC_CAQIM_IEEE_Study project directory.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np
from benchmark import decode_video_y
from compression_robustness import encode_attack
from mccaqim import core, metrics

FIELDS = [
    'video', 'seed', 'codec', 'crf', 'step', 'repeat', 'interleaving',
    'frames', 'physical_bits', 'physical_bits_per_frame',
    'message_bits', 'effective_message_bits_per_frame', 'padding_bits',
    'lossless_raw_ber', 'lossless_payload_ber', 'lossless_payload_exact',
    'cover_stego_psnr_y_db', 'attack_psnr_y_db', 'compressed_raw_ber',
    'compressed_payload_ber', 'compressed_payload_errors',
    'compressed_payload_exact', 'encoded_bytes', 'error',
]


def perm_for(key: bytes, repeat: int, size: int, interleaving: str):
    if interleaving == 'none':
        return None
    seed_bytes = hashlib.sha256(
        key + b'v4a-interleaver' + repeat.to_bytes(4, 'big')
    ).digest()
    rng = np.random.default_rng(int.from_bytes(seed_bytes[:8], 'big'))
    return rng.permutation(size)


def transmit_bits(message: np.ndarray, repeat: int, sites: int,
                  seed: int, bpf: int, permutation):
    coded = np.repeat(message, repeat)
    padding = sites - len(coded)
    if padding < 0:
        raise ValueError('Payload exceeds carrier capacity')
    # The padding is known for experimental reproducibility, but isn't payload.
    fill = np.random.default_rng(2000000 + seed + bpf + repeat).integers(
        0, 2, padding, dtype=np.uint8
    )
    tx = np.concatenate([coded, fill])
    if permutation is not None:
        tx = tx[permutation]
    return tx


def decode_payload(rx: np.ndarray, repeat: int, message_bits: int, permutation):
    if permutation is not None:
        original_order = np.empty_like(rx)
        original_order[permutation] = rx
        rx = original_order
    groups = rx[:message_bits * repeat].reshape(message_bits, repeat)
    # Strict majority: all supported repetition factors are odd.
    return (np.sum(groups, axis=1) > repeat // 2).astype(np.uint8)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--video', default='akiyo.mkv')
    p.add_argument('--frames', type=int, default=32)
    p.add_argument('--size', type=int, default=192)
    p.add_argument('--bpf', type=int, default=50, help='Physical carrier bits per frame')
    p.add_argument('--seed', type=int, default=7)
    p.add_argument('--step', type=float, default=192.)
    p.add_argument('--repeats', nargs='+', type=int, default=[1, 3, 5])
    p.add_argument('--modes', nargs='+', choices=['none', 'shuffled'],
                   default=['none', 'shuffled'])
    p.add_argument('--codec', choices=['libx264', 'libx265'], default='libx265')
    p.add_argument('--crfs', nargs='+', type=int, default=[23, 28])
    p.add_argument('--out', default='qim_v4a_coding_pilot')
    a = p.parse_args()
    if not Path(a.video).is_file():
        p.error(f'Cover video not found: {a.video}')
    if a.size <= 0 or a.size % 16 or a.frames < 16 or a.bpf <= 0:
        p.error('Size must be a positive multiple of 16; frames >=16; bpf >0')
    if a.step <= 0 or not a.crfs or any(not 0 <= q <= 51 for q in a.crfs):
        p.error('step must be positive and CRF values in [0,51]')
    if not a.repeats or any(r < 1 or r % 2 == 0 for r in a.repeats):
        p.error('Repetition factors must be positive odd numbers (e.g. 1 3 5)')
    if not a.modes:
        p.error('At least one interleaving mode is required')
    out = Path(a.out)
    if out.exists() and any(out.iterdir()):
        p.error(f'Output directory not empty; provide a NEW --out: {out}')
    (out / 'encoded').mkdir(parents=True, exist_ok=True)

    cover = decode_video_y(a.video, a.frames, a.size, a.size, 'ffmpeg')
    T, H, W = cover.shape
    sites = T * a.bpf
    max_per_frame = (H // core.B) * (W // core.B)
    if a.bpf > max_per_frame:
        p.error(f'Carrier bits/frame {a.bpf} exceed {max_per_frame} DCT blocks/frame')
    key = hashlib.sha256(f'bench-key-{a.seed}'.encode()).digest()

    with (out / 'raw_results.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for repeat in a.repeats:
            n_message = sites // repeat
            if n_message < 1:
                p.error(f'repeat={repeat} exceeds available carrier count')
            # Same generator family as qim_v3_pilot.py; repeat=1, mode=none
            # reproduces its uncoded step-192 seed-7 condition.
            message = np.random.default_rng(
                1000000 + a.seed + a.bpf
            ).integers(0, 2, n_message, dtype=np.uint8)
            for mode in a.modes:
                permutation = perm_for(key, repeat, sites, mode)
                tx = transmit_bits(message, repeat, sites, a.seed, a.bpf, permutation)
                base = {
                    'video': Path(a.video).stem, 'seed': a.seed,
                    'codec': a.codec, 'step': a.step, 'repeat': repeat,
                    'interleaving': mode, 'frames': T, 'physical_bits': sites,
                    'physical_bits_per_frame': a.bpf,
                    'message_bits': n_message,
                    'effective_message_bits_per_frame': n_message / T,
                    'padding_bits': sites - n_message * repeat,
                }
                try:
                    stego = core.qim_embed(cover, tx, key, step=a.step)
                    lossless = core.qim_extract(stego, key, sites, step=a.step)
                    lossless_payload = decode_payload(lossless, repeat, n_message, permutation)
                    initial = {
                        'lossless_raw_ber': float(np.mean(lossless != tx)),
                        'lossless_payload_ber': float(np.mean(lossless_payload != message)),
                        'lossless_payload_exact': bool(np.array_equal(lossless_payload, message)),
                        'cover_stego_psnr_y_db': float(metrics.psnr(cover, stego)),
                    }
                except Exception as exc:
                    for crf in a.crfs:
                        writer.writerow({**base, 'crf': crf,
                                         'error': f'embed/lossless: {type(exc).__name__}: {exc}'})
                    f.flush()
                    print(f'repeat={repeat}, mode={mode}: embedding failure: {exc}', flush=True)
                    continue

                for crf in a.crfs:
                    row = {**base, 'crf': crf, **initial}
                    filename = f'qim_r{repeat}_{mode}_step{a.step:g}_{a.codec}_crf{crf}.mkv'
                    path = out / 'encoded' / filename
                    try:
                        attacked = encode_attack(stego, path, a.codec, crf, 'ffmpeg')
                        rx = core.qim_extract(attacked, key, sites, step=a.step)
                        payload_rx = decode_payload(rx, repeat, n_message, permutation)
                        wrong = int(np.count_nonzero(payload_rx != message))
                        row.update({
                            'attack_psnr_y_db': float(metrics.psnr(stego, attacked)),
                            'compressed_raw_ber': float(np.mean(rx != tx)),
                            'compressed_payload_ber': wrong / n_message,
                            'compressed_payload_errors': wrong,
                            'compressed_payload_exact': bool(wrong == 0),
                            'encoded_bytes': path.stat().st_size,
                        })
                    except Exception as exc:
                        row['error'] = f'{type(exc).__name__}: {exc}'
                    writer.writerow(row)
                    f.flush()
                    print(
                        f'r={repeat} interleaving={mode} CRF={crf}: '
                        f'rawBER={row.get("compressed_raw_ber", "ERROR")} '
                        f'payloadBER={row.get("compressed_payload_ber", "ERROR")} '
                        f'payloadBits={n_message} PSNR={initial["cover_stego_psnr_y_db"]:.2f}',
                        flush=True,
                    )
    print('Saved:', out / 'raw_results.csv')


if __name__ == '__main__':
    main()
