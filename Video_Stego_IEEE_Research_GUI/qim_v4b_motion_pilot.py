#!/usr/bin/env python3
"""Version 4B pilot: encoder-only motion-guided carrier reinforcement.

Controlled three-way ablation: base fixed-site DCT-QIM, motion-guided
reinforcement, and a within-frame random reinforcement control with identical
numbers of selected sites. Receiver ALWAYS uses the SAME fixed-site DCT-QIM
extractor and DOES NOT require or recompute motion information.

Not original chaotic angle-QIM (MC-CAQIM), not a blind length-decoding method,
and not a proof of motion-based robustness. Use as an experimental baseline.

This script imports qim_v4_coding_pilot.py for the EXACT same coding and
interleaving implementation, and does not modify mccaqim/core.py.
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
from qim_v4_coding_pilot import perm_for, transmit_bits, decode_payload

FIELDS = [
    'video', 'seed', 'codec', 'crf', 'step', 'repeat', 'interleaving',
    'mode', 'boost_fraction', 'min_coef_abs', 'frames',
    'physical_bits', 'physical_bits_per_frame', 'message_bits',
    'effective_message_bits_per_frame', 'boost_requested',
    'boost_changed', 'boost_fallback', 'lossless_raw_ber',
    'lossless_message_ber', 'lossless_message_exact',
    'cover_stego_psnr_y_db', 'attack_psnr_y_db',
    'compressed_raw_ber', 'compressed_message_ber',
    'compressed_message_errors', 'compressed_message_exact',
    'encoded_bytes', 'error',
]


def site_schedule(key: bytes, t: int, nb: int, per: int):
    """Exactly replicate site selection in core.qim_embed / qim_extract."""
    rng = np.random.default_rng(
        int.from_bytes(hashlib.sha256(key).digest()[:8], 'big'))
    return [rng.choice(nb, per, replace=False) for _ in range(t)]


def motion_scores(cover: np.ndarray, positions: list[np.ndarray]):
    """8x8 mean absolute inter-frame luminance differences at fixed sites.

    Encoder-only side information: the receiver never uses these scores.
    """
    tmax = cover.shape[0]
    score = np.zeros((tmax, len(positions[0])), dtype=np.float64)
    for t in range(1, tmax):
        delta = np.abs(cover[t].astype(np.float64) -
                       cover[t - 1].astype(np.float64))
        score[t] = core.to_blocks(delta)[positions[t]].mean(axis=(1, 2))
    return score


def boost_masks(mode: str, key: bytes, scores: np.ndarray, fraction: float):
    tmax, per = scores.shape
    mask = np.zeros((tmax, per), dtype=bool)
    if mode == 'base':
        return mask
    k = int(np.floor(per * fraction))
    if k == 0:
        return mask
    random_seed = hashlib.sha256(key + b'v4b-random-control').digest()
    rng = np.random.default_rng(int.from_bytes(random_seed[:8], 'big'))
    for t in range(1, tmax):  # no artificial motion score on frame zero
        if mode == 'motion':
            winners = np.argsort(-scores[t], kind='stable')[:k]
        elif mode == 'random':
            winners = rng.choice(per, k, replace=False)
        else:
            raise ValueError(f'Unknown ablation mode {mode!r}')
        mask[t, winners] = True
    return mask


def q_lattice_near_x_with_min_abs(x: np.ndarray, bits: np.ndarray,
                                  step: float, min_abs: float):
    """Closest point to x in the bit's base QIM lattice with |q|>=min_abs.

    Crucially, the receiver sees exactly the same bit lattice as core.qim_extract;
    no receiver-side motion map or variable quantizer step is needed.
    """
    offsets = bits.astype(np.float64) * (step / 2)
    baseline_q = step * np.round((x - offsets) / step) + offsets
    q_pos = offsets + step * np.ceil((min_abs - offsets) / step)
    q_neg = offsets + step * np.floor((-min_abs - offsets) / step)
    constrained = np.where(np.abs(q_pos - x) <= np.abs(q_neg - x), q_pos, q_neg)
    return np.where(np.abs(baseline_q) >= min_abs, baseline_q, constrained)


def embed_motion_variant(cover: np.ndarray, tx: np.ndarray, key: bytes,
                         step: float, positions: list[np.ndarray],
                         selected_mask: np.ndarray, min_coef_abs: float,
                         baseline_stego: np.ndarray):
    """Reinforce only selected blocks. Revert sites that fail lossless QIM reading."""
    stego = baseline_stego.copy()
    tmax, h, w = cover.shape
    per = len(positions[0])
    row, col = core.QIM_COEF
    requested = int(selected_mask.sum())
    changed = 0
    fallback = 0
    for t in range(tmax):
        i = np.flatnonzero(selected_mask[t])
        if i.size == 0:
            continue
        pos = positions[t][i]
        bits = tx[t * per + i]
        blocks = core.to_blocks(cover[t])[pos]
        coefs = core.dct_blocks(blocks)
        x = coefs[:, row, col]
        targets = q_lattice_near_x_with_min_abs(x, bits, step, min_coef_abs)
        base_targets = step * np.round((x - bits * step / 2) / step) + bits * step / 2
        altering = ~np.isclose(targets, base_targets)
        if not np.any(altering):
            continue
        coefs[:, row, col] = targets
        modified = np.clip(np.rint(core.idct_blocks(coefs)), 0, 255).astype(np.uint8)
        # Check each modified site against the universal (motion-free) reader.
        x_read = core.dct_blocks(modified)[:, row, col]
        d0 = np.abs(x_read - step * np.round(x_read / step))
        d1 = np.abs(x_read - (step * np.round((x_read - step / 2) / step) + step / 2))
        decoded = (d1 < d0).astype(np.uint8)
        valid = altering & (decoded == bits)
        fallback += int(np.count_nonzero(altering & ~valid))
        if np.any(valid):
            stego_blocks = core.to_blocks(stego[t]).copy()
            stego_blocks[pos[valid]] = modified[valid]
            stego[t] = core.from_blocks(stego_blocks, h, w)
            changed += int(np.count_nonzero(valid))
    return stego, requested, changed, fallback


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--video', default='coastguard.mkv')
    p.add_argument('--frames', type=int, default=32)
    p.add_argument('--size', type=int, default=192)
    p.add_argument('--bpf', type=int, default=50)
    p.add_argument('--seed', type=int, default=7)
    p.add_argument('--step', type=float, default=192.0)
    p.add_argument('--repeat', type=int, default=5)
    p.add_argument('--interleaving', choices=['none', 'shuffled'], default='shuffled')
    p.add_argument('--modes', nargs='+', choices=['base', 'motion', 'random'],
                   default=['base', 'motion', 'random'])
    p.add_argument('--boost-fraction', type=float, default=0.25,
                   help='Fraction of fixed-site carriers reinforced in each frame after frame 0')
    p.add_argument('--min-coef-abs', type=float, default=96.,
                   help='Absolute DCT coefficient floor (encoder only) at reinforced sites')
    p.add_argument('--codec', choices=['libx264', 'libx265'], default='libx265')
    p.add_argument('--crfs', nargs='+', type=int, default=[23])
    p.add_argument('--out', default='qim_v4b_motion_pilot')
    a = p.parse_args()
    if not Path(a.video).is_file():
        p.error(f'Cover video missing: {a.video}')
    if a.frames < 16 or a.size <= 0 or a.size % 16 or a.bpf <= 0 or a.step <= 0:
        p.error('frames >=16, size a positive multiple of 16, bpf>0, step>0 required')
    if a.repeat < 1 or a.repeat % 2 == 0:
        p.error('repeat must be positive and odd')
    if a.bpf > (a.size // core.B) ** 2:
        p.error('bpf exceeds spatial block capacity')
    if not (0 <= a.boost_fraction <= 1) or a.min_coef_abs < 0:
        p.error('boost-fraction must be in [0,1]; min-coef-abs >= 0')
    if not a.crfs or any(q < 0 or q > 51 for q in a.crfs):
        p.error('CRFs must be in [0,51]')
    out = Path(a.out)
    if out.exists() and any(out.iterdir()):
        p.error(f'Output directory not empty: {out}; choose a NEW --out')
    (out / 'encoded').mkdir(parents=True, exist_ok=True)

    cover = decode_video_y(a.video, a.frames, a.size, a.size, 'ffmpeg')
    tmax, h, w = cover.shape
    total = tmax * a.bpf
    nmessage = total // a.repeat
    if nmessage < 1:
        p.error('repeat exceeds physical bit capacity')
    key = hashlib.sha256(f'bench-key-{a.seed}'.encode()).digest()
    msg = np.random.default_rng(1000000 + a.seed + a.bpf).integers(
        0, 2, nmessage, dtype=np.uint8)
    permutation = perm_for(key, a.repeat, total, a.interleaving)
    tx = transmit_bits(msg, a.repeat, total, a.seed, a.bpf, permutation)
    positions = site_schedule(key, tmax, (h // core.B) * (w // core.B), a.bpf)
    scores = motion_scores(cover, positions)
    baseline = core.qim_embed(cover, tx, key, step=a.step)
    video_name = Path(a.video).stem

    with (out / 'raw_results.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, FIELDS)
        writer.writeheader()
        for mode in a.modes:
            mask = boost_masks(mode, key, scores, a.boost_fraction)
            if mode == 'base':
                stego, nreq, nchanged, nfallback = baseline, 0, 0, 0
            else:
                stego, nreq, nchanged, nfallback = embed_motion_variant(
                    cover, tx, key, a.step, positions, mask,
                    a.min_coef_abs, baseline)
            recovery = core.qim_extract(stego, key, total, step=a.step)
            payload = decode_payload(recovery, a.repeat, nmessage, permutation)
            lossless_raw = float(np.mean(recovery != tx))
            lossless_msg = float(np.mean(payload != msg))
            quality = float(metrics.psnr(cover, stego))
            base = {
                'video': video_name, 'seed': a.seed,
                'codec': a.codec, 'step': a.step, 'repeat': a.repeat,
                'interleaving': a.interleaving, 'mode': mode,
                'boost_fraction': a.boost_fraction, 'min_coef_abs': a.min_coef_abs,
                'frames': tmax, 'physical_bits': total,
                'physical_bits_per_frame': a.bpf, 'message_bits': nmessage,
                'effective_message_bits_per_frame': nmessage / tmax,
                'boost_requested': nreq, 'boost_changed': nchanged,
                'boost_fallback': nfallback, 'lossless_raw_ber': lossless_raw,
                'lossless_message_ber': lossless_msg,
                'lossless_message_exact': bool(np.array_equal(payload, msg)),
                'cover_stego_psnr_y_db': quality,
            }
            for crf in a.crfs:
                row = {**base, 'crf': crf}
                path = (out / 'encoded' /
                        f'{video_name}_{mode}_step{a.step:g}_r{a.repeat}_{a.codec}_crf{crf}.mkv')
                try:
                    attacked = encode_attack(stego, path, a.codec, crf, 'ffmpeg')
                    rx = core.qim_extract(attacked, key, total, step=a.step)
                    received_msg = decode_payload(rx, a.repeat, nmessage, permutation)
                    errors = int(np.count_nonzero(received_msg != msg))
                    row.update({
                        'attack_psnr_y_db': float(metrics.psnr(stego, attacked)),
                        'compressed_raw_ber': float(np.mean(rx != tx)),
                        'compressed_message_ber': errors / nmessage,
                        'compressed_message_errors': errors,
                        'compressed_message_exact': errors == 0,
                        'encoded_bytes': path.stat().st_size,
                    })
                except Exception as ex:
                    row['error'] = f'{type(ex).__name__}: {ex}'
                writer.writerow(row)
                f.flush()
                print(f'{mode} CRF={crf}: messageBER='
                      f'{row.get("compressed_message_ber", "ERROR")} '
                      f'errors={row.get("compressed_message_errors", "ERROR")}/{nmessage} '
                      f'PSNR={quality:.2f}dB '
                      f'boosted={nchanged}/{nreq} '
                      f'losslessBER={lossless_raw:.4f}', flush=True)
    print('Saved:', out / 'raw_results.csv')


if __name__ == '__main__':
    main()
