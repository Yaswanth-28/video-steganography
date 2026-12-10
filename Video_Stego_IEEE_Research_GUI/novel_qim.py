#!/usr/bin/env python3
"""Experimental frame-diverse repetition / QIM confidence decoder (v2).

The baseline carrier schedule, DCT coefficient and QIM formula are UNCHANGED.
The two experimental changes are (a) assign five repeats of each packet bit
across five DISTINCT frames, and (b) vote using signed nearest-lattice margin.
Neither is encryption, a cryptographic authentication scheme, novel by itself,
or guaranteed to improve compression recovery.  Tests/ablations are mandatory.
"""
from __future__ import annotations

import hashlib

import numpy as np

from mccaqim import core
from qim_v5_pilot import (
    CRC_BITS, decode_packet, interleave, make_packet, payload_crc,
)

INTERLEAVERS = ('random', 'frame_diverse')
DECODERS = ('majority', 'confidence')


def frame_diverse_permutation(key: bytes, n_frames: int, bpf: int,
                              packet_bits: int, repetitions: int = 5) -> np.ndarray:
    """Return slot->coded-index permutation used by original v5 packet format.

    For each packet bit, every repeated copy belongs to a different frame.
    Frame and within-frame slot ordering depend only on the key and public
    settings (including packet length), never on message content or video.
    Packet padding is mapped into remaining carrier slots.
    """
    if n_frames < repetitions or bpf < 1 or packet_bits < 1 or repetitions < 2:
        raise ValueError('Need at least five frames, positive bpf and packet bits')
    physical = n_frames * bpf
    n_coded = packet_bits * repetitions
    if n_coded > physical:
        raise ValueError('Coded packet exceeds frame capacity')
    signature = (b'frame-diverse-v1\x00' + bytes(key) +
                 n_frames.to_bytes(4, 'big') + bpf.to_bytes(4, 'big') +
                 packet_bits.to_bytes(4, 'big') + repetitions.to_bytes(2, 'big'))
    seed = hashlib.sha256(signature).digest()
    rng = np.random.default_rng(int.from_bytes(seed[:8], 'big'))
    frame_order = rng.permutation(n_frames)
    slots = [rng.permutation(bpf) for _ in range(n_frames)]
    consumed = np.zeros(n_frames, dtype=np.int64)
    mapping = np.full(physical, -1, dtype=np.int64)
    for packet_idx in range(packet_bits):
        # Consecutive positions in a KEY-SHUFFLED frame order: distinct frames.
        # Round-robin across packets gives at most ceil(n_coded/n_frames)
        # visits/frame, so no frame exceeds bpf.
        for repeat in range(repetitions):
            rank = (packet_idx * repetitions + repeat) % n_frames
            frame = int(frame_order[rank])
            count = int(consumed[frame])
            if count >= bpf:
                raise RuntimeError('Frame allocation exceeded capacity')
            carrier_slot = frame * bpf + int(slots[frame][count])
            mapping[carrier_slot] = packet_idx * repetitions + repeat
            consumed[frame] += 1
    empty = np.flatnonzero(mapping < 0)
    padding = np.arange(n_coded, physical, dtype=np.int64)
    mapping[empty] = rng.permutation(padding)
    if np.any(np.sort(mapping) != np.arange(physical)):
        raise AssertionError('Internal interleaver permutation error')
    return mapping


def permutation_for(key: bytes, n_frames: int, bpf: int,
                    message_bits: int, interleaver: str) -> np.ndarray:
    """Create compatible slot->packet-order permutation from sidecar fields."""
    if interleaver not in INTERLEAVERS:
        raise ValueError('Unsupported interleaver: ' + str(interleaver))
    total = n_frames * bpf
    if message_bits <= 0 or (message_bits + CRC_BITS) * 5 > total:
        raise ValueError('Payload does not fit in repetition-5 carriers')
    if interleaver == 'random':
        # Preserve exact v5 scheme for comparison AND old GUI sidecars.
        return interleave(key, 'rep5', total)
    return frame_diverse_permutation(key, n_frames, bpf, message_bits + CRC_BITS)


def encode_packet_v2(message: np.ndarray, key: bytes, n_frames: int,
                     bpf: int, interleaver: str, seed: int = 7):
    """Pack payload+CRC, repeat 5, add filler and key-interleave to frame slots."""
    bits = np.asarray(message, dtype=np.uint8)
    if bits.ndim != 1 or np.any(bits > 1):
        raise ValueError('message must contain binary bits')
    packet = make_packet(bits)
    coded = np.repeat(packet, 5)
    physical = n_frames * bpf
    if len(coded) > physical:
        raise ValueError('Coded message exceeds carrier capacity')
    # Match original v5 filler so baselines differ only by interleaving.
    filler = np.random.default_rng(900000 + seed + len(coded)).integers(
        0, 2, physical - len(coded), dtype=np.uint8)
    data = np.concatenate((coded, filler))
    perm = permutation_for(key, n_frames, bpf, len(bits), interleaver)
    return data[perm], perm, len(coded), len(filler)


def extract_lattice_confidence(frames: np.ndarray, key: bytes, n_bits: int,
                               step: float = 256.0) -> tuple[np.ndarray, np.ndarray]:
    """Return hard QIM decisions and signed normalized nearest-lattice margins.

    Confidence > 0 favors bit 1, < 0 favors bit 0. Magnitude describes
    relative nearest-lattice distance. Shape matches core.qim_extract exactly.
    Ties become hard bit 0 and confidence 0; decoder resolves exact ties as 0.
    Uses identical keyed block site schedule to core.qim_extract.
    """
    frames = np.asarray(frames, dtype=np.uint8)
    if frames.ndim != 3:
        raise ValueError('Expected video shape T x H x W')
    tmax, height, width = frames.shape
    if tmax < 1 or height % core.B or width % core.B:
        raise ValueError('Frame dimensions must be divisible by 8')
    if not 0 < step <= 4096 or n_bits < 1:
        raise ValueError('Invalid QIM step or bit count')
    nb = (height // core.B) * (width // core.B)
    per = (n_bits + tmax - 1) // tmax
    if per > nb:
        raise ValueError('Not enough distinct 8x8 sites per frame')
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(key).digest()[:8], 'big'))
    hard_parts = []
    margins = []
    for frame in frames:
        pos = rng.choice(nb, per, replace=False)
        x = core.dct_blocks(core.to_blocks(frame)[pos])[:, core.QIM_COEF[0], core.QIM_COEF[1]]
        d0 = np.abs(x - step * np.round(x / step))
        d1 = np.abs(x - (step * np.round((x - step / 2) / step) + step / 2))
        # Relative-lattice margin, bounded by [-1,1]; no trainable weights.
        margin = (d0 - d1) / (d0 + d1 + 1e-12)
        hard_parts.append((d1 < d0).astype(np.uint8))
        margins.append(margin.astype(np.float64))
    return np.concatenate(hard_parts)[:n_bits], np.concatenate(margins)[:n_bits]


def decode_packet_v2(received: np.ndarray, perm: np.ndarray, message_bits: int,
                     decoder: str, confidences: np.ndarray | None = None):
    """Decode packet and check CRC with baseline or relative-confidence voting."""
    if decoder not in DECODERS:
        raise ValueError('Unsupported decoder: ' + str(decoder))
    rx = np.asarray(received, dtype=np.uint8)
    p = np.asarray(perm, dtype=np.int64)
    if rx.ndim != 1 or p.shape != rx.shape:
        raise ValueError('Received bits and permutation must have identical 1D lengths')
    packet_bits = message_bits + CRC_BITS
    if message_bits < 1 or packet_bits * 5 > rx.size:
        raise ValueError('Message size exceeds available coded bits')
    if decoder == 'majority':
        return decode_packet(rx, 'rep5', message_bits, p)
    if confidences is None:
        raise ValueError('Confidence decoding requires QIM lattice margins')
    scores = np.asarray(confidences, dtype=np.float64)
    if scores.shape != rx.shape or not np.all(np.isfinite(scores)):
        raise ValueError('Invalid confidence scores')
    unshuffled = np.empty_like(scores)
    unshuffled[p] = scores
    votes = unshuffled[:packet_bits * 5].reshape(packet_bits, 5).sum(axis=1)
    packet = (votes > 0).astype(np.uint8)
    payload = packet[:message_bits]
    crc_ok = bool(np.array_equal(packet[message_bits:], payload_crc(payload)))
    return payload, crc_ok


def recover_packet(frames: np.ndarray, key: bytes, n_frames: int, bpf: int,
                   message_bits: int, step: float, interleaver: str,
                   decoder: str):
    """Convenience path for GUI/benchmark; old majority decoder remains exact."""
    physical = n_frames * bpf
    p = permutation_for(key, n_frames, bpf, message_bits, interleaver)
    if decoder == 'majority':
        rx = core.qim_extract(frames, key, physical, step=step)
        msg, crc_ok = decode_packet_v2(rx, p, message_bits, decoder)
    else:
        rx, scores = extract_lattice_confidence(frames, key, physical, step=step)
        msg, crc_ok = decode_packet_v2(rx, p, message_bits, decoder, scores)
    return msg, crc_ok
