#!/usr/bin/env python3
"""Version 5 research prototype: fixed-site DCT-QIM + channel coding.

Compares rate-1/2 convolutional coding (K=7, 171/133 octal, hard-decision
Viterbi decoding) with optional 5x repetition. Both are key-interleaved and
use the SAME existing fixed-site scalar DCT-QIM channel. Optional transmitter-
only motion reinforcement is compared to base and count-matched random control.
A CRC-32 detects remaining payload errors; it is NOT authentication. This is
NOT chaotic angle-QIM and is NOT a blind length-decoding or secure encryption
system. Its results are experiments, not a claim of robustness.

Dependencies are the user's existing mccaqim, benchmark,
compression_robustness, qim_v4b_motion_pilot, qim_v4d_matched_control files.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import zlib
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from benchmark import decode_video_y
from compression_robustness import encode_attack
from mccaqim import core, metrics
from qim_v4b_motion_pilot import (
    site_schedule, motion_scores, boost_masks, embed_motion_variant,
)
from qim_v4d_matched_control import (
    changed_indices, candidate_delta_sse, choose_random_site_sets,
    assemble_control,
)

MEMORY = 6
CRC_BITS = 32
GENS = (0o171, 0o133)
STATES = 1 << MEMORY
_INF = 1_000_000_000
_TRANSITIONS = np.empty((STATES, 2), dtype=np.uint8)
_OUTPUTS = np.empty((STATES, 2, 2), dtype=np.uint8)
for _s in range(STATES):
    for _bit in (0, 1):
        _reg = ((_s << 1) | _bit) & ((1 << (MEMORY + 1)) - 1)
        _TRANSITIONS[_s, _bit] = _reg & (STATES - 1)
        for _j, _g in enumerate(GENS):
            _OUTPUTS[_s, _bit, _j] = (_reg & _g).bit_count() % 2

FIELDS = [
    'video', 'seed', 'codec', 'crf', 'coding', 'mode', 'frames', 'width',
    'physical_bpf', 'physical_bits', 'message_bits', 'effective_message_bpf',
    'code_bits', 'padding_bits', 'step', 'boost_fraction', 'min_coef_abs',
    'boost_changed', 'psnr_gap_to_motion_db', 'embedding_psnr_db',
    'lossless_raw_ber', 'lossless_message_ber', 'lossless_crc_ok',
    'lossless_message_exact', 'attack_psnr_db', 'compressed_raw_ber',
    'compressed_message_ber', 'compressed_message_errors',
    'compressed_crc_ok', 'compressed_message_exact', 'encoded_bytes', 'error',
]


def conv_encode(information: np.ndarray) -> np.ndarray:
    """Convolutional rate-1/2 code, 6 zero tail bits; input is unpadded packet."""
    bits = np.asarray(information, dtype=np.uint8)
    if bits.ndim != 1 or np.any(bits > 1):
        raise ValueError('information must be a one-dimensional bit array')
    state = 0
    out = np.empty(2 * (len(bits) + MEMORY), dtype=np.uint8)
    for i, bit in enumerate(np.concatenate([bits, np.zeros(MEMORY, np.uint8)])):
        b = int(bit)
        out[2 * i : 2 * i + 2] = _OUTPUTS[state, b]
        state = int(_TRANSITIONS[state, b])
    assert state == 0
    return out


def conv_decode(received: np.ndarray, information_bits: int) -> np.ndarray:
    """Hard-decision 64-state Viterbi; terminated encoder, known bit count."""
    rx = np.asarray(received, dtype=np.uint8)
    steps = information_bits + MEMORY
    if rx.shape != (2 * steps,) or np.any(rx > 1):
        raise ValueError('received shape/bit values do not match code length')
    cost = np.full(STATES, _INF, dtype=np.int32)
    cost[0] = 0
    history_state = np.zeros((steps, STATES), dtype=np.uint8)
    history_bit = np.zeros((steps, STATES), dtype=np.uint8)
    for t in range(steps):
        next_cost = np.full(STATES, _INF, dtype=np.int32)
        a = int(rx[2 * t])
        b = int(rx[2 * t + 1])
        for s in range(STATES):
            if cost[s] >= _INF:
                continue
            for bit in (0, 1):
                next_s = int(_TRANSITIONS[s, bit])
                mismatch = int(_OUTPUTS[s, bit, 0] != a) + int(_OUTPUTS[s, bit, 1] != b)
                candidate = int(cost[s]) + mismatch
                if candidate < next_cost[next_s]:
                    next_cost[next_s] = candidate
                    history_state[t, next_s] = s
                    history_bit[t, next_s] = bit
        cost = next_cost
    state = 0  # end-state known from zero-tail termination
    decoded = np.empty(steps, dtype=np.uint8)
    for t in range(steps - 1, -1, -1):
        decoded[t] = history_bit[t, state]
        state = int(history_state[t, state])
    return decoded[:information_bits]


def payload_crc(payload: np.ndarray) -> np.ndarray:
    """CRC-32 of explicit bit length plus packed payload; integrity detection only."""
    packed = np.packbits(payload).tobytes()
    checksum = zlib.crc32(len(payload).to_bytes(4, 'big') + packed) & 0xffffffff
    return np.unpackbits(np.frombuffer(checksum.to_bytes(4, 'big'), np.uint8)).copy()


def interleave(key: bytes, coding: str, n: int) -> np.ndarray:
    seed = hashlib.sha256(key + b'v5-interleave-' + coding.encode() + n.to_bytes(8, 'big')).digest()
    rng = np.random.default_rng(int.from_bytes(seed[:8], 'big'))
    return rng.permutation(n)


def make_packet(message: np.ndarray) -> np.ndarray:
    return np.concatenate((message, payload_crc(message)))


def encode_packet(message: np.ndarray, coding: str, physical_bits: int, key: bytes, seed: int):
    packet = make_packet(message)
    if coding == 'conv':
        coded = conv_encode(packet)
    elif coding == 'rep5':
        coded = np.repeat(packet, 5)
    else:
        raise ValueError('Unsupported code: ' + coding)
    if len(coded) > physical_bits:
        raise ValueError('Coded message exceeds carrier capacity')
    pad = physical_bits - len(coded)
    rng = np.random.default_rng(900000 + seed + len(coded))
    fill = rng.integers(0, 2, pad, dtype=np.uint8)
    original_order = np.concatenate((coded, fill))
    perm = interleave(key, coding, physical_bits)
    return original_order[perm], perm, len(coded), pad


def decode_packet(received: np.ndarray, coding: str, message_bits: int, perm: np.ndarray):
    unshuffled = np.empty_like(received)
    unshuffled[perm] = received
    packet_bits = message_bits + CRC_BITS
    if coding == 'conv':
        packet = conv_decode(unshuffled[:2 * (packet_bits + MEMORY)], packet_bits)
    elif coding == 'rep5':
        groups = unshuffled[:5 * packet_bits].reshape(packet_bits, 5)
        packet = (groups.sum(axis=1) >= 3).astype(np.uint8)
    else:
        raise ValueError('Unsupported code')
    payload = packet[:message_bits]
    is_crc_valid = bool(np.array_equal(packet[message_bits:], payload_crc(payload)))
    return payload, is_crc_valid


def capacity(physical_bits: int, coding: str) -> int:
    if coding == 'conv':
        return physical_bits // 2 - MEMORY - CRC_BITS
    if coding == 'rep5':
        return physical_bits // 5 - CRC_BITS
    raise ValueError('Unsupported code')


def self_test():
    key = hashlib.sha256(b'v5-test-key').digest()
    for coding in ('conv', 'rep5'):
        n = capacity(1600, coding)
        msg = np.random.default_rng(28).integers(0, 2, n, dtype=np.uint8)
        tx, perm, used, pad = encode_packet(msg, coding, 1600, key, 7)
        decoded, crc_ok = decode_packet(tx, coding, n, perm)
        assert crc_ok and np.array_equal(decoded, msg)
        assert len(tx) == 1600 and used + pad == 1600
        broken = tx.copy()
        broken[perm[0]] ^= 1  # one coded-bit error; both codes should recover it
        decoded, crc_ok = decode_packet(broken, coding, n, perm)
        assert crc_ok and np.array_equal(decoded, msg), coding
        print(f'{coding}: code/decoder/interleaver/CRC self-test PASSED; '
              f'capacity={n} useful bits (32 frames = {n/32:.3f} bpf)')
    print('All Version 5 coding self-tests passed.')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--self-test', action='store_true', help='Check coding independently of video')
    p.add_argument('--video', default='akiyo.mkv')
    p.add_argument('--frames', type=int, default=32)
    p.add_argument('--size', type=int, default=192)
    p.add_argument('--bpf', type=int, default=50, help='Physical carrier bits/frame')
    p.add_argument('--seed', type=int, default=7)
    p.add_argument('--step', type=float, default=192.)
    p.add_argument('--codings', nargs='+', choices=['conv', 'rep5'], default=['conv'])
    p.add_argument('--message-bits', type=int, default=None,
                   help='Optional SAME useful-message length for each code; must fit all code capacities')
    p.add_argument('--modes', nargs='+', choices=['base', 'motion', 'random'],
                   default=['base', 'motion', 'random'])
    p.add_argument('--boost-fraction', type=float, default=0.20)
    p.add_argument('--min-coef-abs', type=float, default=96.)
    p.add_argument('--random-trials', type=int, default=200,
                   help='PSNR-only matched-control search; no compression BER used')
    p.add_argument('--codec', choices=['libx264', 'libx265'], default='libx265')
    p.add_argument('--crfs', nargs='+', type=int, default=[23, 28])
    p.add_argument('--out', default='qim_v5_pilot_results')
    a = p.parse_args()
    if a.self_test:
        self_test()
        return
    if not Path(a.video).is_file():
        p.error(f'Video missing: {a.video}')
    if a.frames < 16 or a.size < 16 or a.size % 16 or a.bpf < 1 or a.step <= 0:
        p.error('Require frames>=16, size multiple of 16, bpf>=1, step>0')
    if a.bpf > (a.size // core.B)**2:
        p.error('Physical bpf exceeds one DCT carrier per 8x8 block')
    if not 0 <= a.boost_fraction <= 1 or a.min_coef_abs < 0 or a.random_trials < 1:
        p.error('Invalid reinforcement or random-control settings')
    if not a.crfs or any(c < 0 or c > 51 for c in a.crfs):
        p.error('CRF must be in 0..51')
    if a.message_bits is not None and a.message_bits < 16:
        p.error('--message-bits must be >=16')
    out = Path(a.out)
    if out.exists() and any(out.iterdir()):
        p.error(f'Output already exists and is not empty: {out}; choose a NEW --out')

    cover = decode_video_y(a.video, a.frames, a.size, a.size, 'ffmpeg')
    tmax, h, w = cover.shape
    physical = tmax * a.bpf
    key = hashlib.sha256(f'bench-key-{a.seed}'.encode()).digest()
    positions = site_schedule(key, tmax, (h // core.B) * (w // core.B), a.bpf)
    scores = motion_scores(cover, positions)
    (out / 'encoded').mkdir(parents=True, exist_ok=True)
    metadata = {
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'arguments': vars(a),
        'notes': 'CRC32 is error detection, not authentication. No encryption or blind message-length extraction. '
                 'Scalar DCT-QIM, not chaotic angle-QIM. All BER results use known message length.',
    }
    (out / 'metadata.json').write_text(json.dumps(metadata, indent=2))

    with (out / 'raw_results.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, FIELDS)
        writer.writeheader()
        for coding in a.codings:
            nmsg = capacity(physical, coding) if a.message_bits is None else a.message_bits
            if nmsg > capacity(physical, coding):
                p.error(f'--message-bits={nmsg} exceeds {coding} capacity {capacity(physical, coding)}')
            if nmsg < 16:
                p.error(f'Insufficient physical capacity for coding={coding}')
            msg = np.random.default_rng(1000000 + a.seed + a.bpf).integers(0, 2, nmsg, dtype=np.uint8)
            tx, perm, used, padding = encode_packet(msg, coding, physical, key, a.seed)
            baseline = core.qim_embed(cover, tx, key, step=a.step)

            motion = None
            nchanged = 0
            if 'motion' in a.modes or 'random' in a.modes:
                mask = boost_masks('motion', key, scores, a.boost_fraction)
                motion, _, nchanged, _ = embed_motion_variant(
                    cover, tx, key, a.step, positions, mask, a.min_coef_abs, baseline)
            configs = [('base', baseline, 0)] if 'base' in a.modes else []
            if 'motion' in a.modes:
                configs.append(('motion', motion, nchanged))
            if 'random' in a.modes:
                all_mask = np.ones((tmax, a.bpf), dtype=bool)
                all_mask[0] = False
                candidate, _, _, _ = embed_motion_variant(
                    cover, tx, key, a.step, positions, all_mask, a.min_coef_abs, baseline)
                motion_indices = changed_indices(baseline, motion, positions)
                possible_indices = changed_indices(baseline, candidate, positions)
                counts = [len(x) for x in motion_indices]
                if sum(counts) != nchanged:
                    raise RuntimeError('Motion changed-count verification failed')
                if not all(len(x) >= k for x, k in zip(possible_indices, counts)):
                    raise RuntimeError('Not enough valid random control sites')
                deltas = candidate_delta_sse(cover, baseline, candidate, positions)
                target_sse = sum(float(d[idx].sum()) for d, idx in zip(deltas, motion_indices))
                random_key = hashlib.sha256(key + b'v5-random-' + coding.encode()).digest()
                rng = np.random.default_rng(int.from_bytes(random_key[:8], 'big'))
                picked = choose_random_site_sets(possible_indices, counts, deltas,
                                                 target_sse, rng, a.random_trials)
                random_variant = assemble_control(baseline, candidate, positions, picked)
                random_counts = changed_indices(baseline, random_variant, positions)
                if [len(x) for x in random_counts] != counts:
                    raise RuntimeError('Random control does not match motion modification counts')
                configs.append(('random', random_variant, nchanged))

            motion_psnr = float(metrics.psnr(cover, motion)) if motion is not None else None
            for mode, stego, changed in configs:
                recovered = core.qim_extract(stego, key, physical, step=a.step)
                decoded0, crc0 = decode_packet(recovered, coding, nmsg, perm)
                lossless_errs = int(np.count_nonzero(decoded0 != msg))
                psnr = float(metrics.psnr(cover, stego))
                initial = dict(
                    video=Path(a.video).stem, seed=a.seed, codec=a.codec, coding=coding,
                    mode=mode, frames=tmax, width=w, physical_bpf=a.bpf,
                    physical_bits=physical, message_bits=nmsg,
                    effective_message_bpf=nmsg / tmax, code_bits=used, padding_bits=padding,
                    step=a.step, boost_fraction=a.boost_fraction,
                    min_coef_abs=a.min_coef_abs, boost_changed=changed,
                    psnr_gap_to_motion_db=(psnr - motion_psnr) if motion_psnr is not None else '',
                    embedding_psnr_db=psnr,
                    lossless_raw_ber=float(np.mean(recovered != tx)),
                    lossless_message_ber=lossless_errs / nmsg,
                    lossless_crc_ok=crc0, lossless_message_exact=lossless_errs == 0,
                )
                if lossless_errs or not crc0:
                    print(f'WARNING: Lossless control failed: {coding} {mode}, '
                          f'errors={lossless_errs}, CRC={crc0}', flush=True)
                for crf in a.crfs:
                    row = {**initial, 'crf': crf}
                    name = f'{Path(a.video).stem}_v5_{coding}_{mode}_{a.codec}_crf{crf}.mkv'
                    dest = out / 'encoded' / name
                    try:
                        attacked = encode_attack(stego, dest, a.codec, crf, 'ffmpeg')
                        rx = core.qim_extract(attacked, key, physical, step=a.step)
                        decoded, crc_ok = decode_packet(rx, coding, nmsg, perm)
                        errors = int(np.count_nonzero(decoded != msg))
                        row.update(
                            attack_psnr_db=float(metrics.psnr(stego, attacked)),
                            compressed_raw_ber=float(np.mean(rx != tx)),
                            compressed_message_ber=errors / nmsg,
                            compressed_message_errors=errors,
                            compressed_crc_ok=crc_ok,
                            compressed_message_exact=errors == 0,
                            encoded_bytes=dest.stat().st_size,
                        )
                        print(f'{coding:4s} {mode:6s} CRF={crf}: '
                              f'errors={errors}/{nmsg} BER={100*errors/nmsg:.2f}% '
                              f'CRC={crc_ok} PSNR={psnr:.2f}dB '
                              f'changed={changed}', flush=True)
                    except Exception as exc:
                        row['error'] = f'{type(exc).__name__}: {exc}'
                        print('ERROR:', coding, mode, crf, row['error'], flush=True)
                    writer.writerow(row)
                    f.flush()
    print('Saved:', out / 'raw_results.csv')


if __name__ == '__main__':
    main()
