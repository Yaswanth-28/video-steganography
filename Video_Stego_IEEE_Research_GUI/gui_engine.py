#!/usr/bin/env python3
"""Usable local demonstration engine for the evaluated scalar DCT-QIM method.

This file is a GUI companion, NOT the experimental dataset from the paper.
It embeds UTF-8 text (not encrypted) in a lossless FFV1 video with known-
length sidecar metadata, optional H.264/H.265 attack, repetition/interleaving,
and CRC-32 detection. All key use is for carrier placement and interleaving;
CRC is error detection, NOT authentication.  The original study used generated
random messages, and the GUI demo's use of arbitrary text is an extension.
"""
from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from benchmark import decode_video_y
from compression_robustness import encode_attack
from mccaqim import core, metrics
from mccaqim.videoio import write_ffv1
from qim_v5_pilot import capacity
from novel_qim import (INTERLEAVERS, DECODERS, encode_packet_v2, recover_packet)

MAGIC = 'Keyed-DCTQIM-GUI-1'


def _key(passphrase: str) -> bytes:
    if not passphrase or len(passphrase.strip()) < 4:
        raise ValueError('Enter a passphrase of at least 4 characters (longer is recommended).')
    return hashlib.sha256(b'dctqim-gui-v1\0' + passphrase.encode('utf-8')).digest()


def _validate_settings(frames: int, size: int, bpf: int, step: float):
    if frames < 16 or frames > 500:
        raise ValueError('Frames must be between 16 and 500.')
    if size < 64 or size > 1024 or size % 16:
        raise ValueError('Video width/height must be a multiple of 16, between 64 and 1024.')
    if bpf < 1 or bpf > (size // core.B) ** 2:
        raise ValueError('Physical bits/frame exceeds the number of DCT blocks.')
    if not (0 < step <= 4096):
        raise ValueError('QIM step must be positive and at most 4096.')


def _safe_stem(filename: str) -> str:
    stem = re.sub(r'[^A-Za-z0-9_-]+', '_', Path(filename).stem).strip('_')
    return (stem[:42] or 'video')


def _roundtrip_decode(video_path: Path, meta: dict, key: bytes):
    y = decode_video_y(video_path, meta['frames'], meta['size'], meta['size'], 'ffmpeg')
    if len(y) != meta['frames']:
        raise ValueError(f'Video has {len(y)} readable frames, expected {meta["frames"]}.')
    decoded, crc_ok = recover_packet(
        y, key, meta['frames'], meta['bpf'], meta['message_bits'], meta['step'],
        meta.get('interleaver', 'random'), meta.get('decoder', 'majority'))
    if len(decoded) % 8:
        raise ValueError('Metadata message length must be a multiple of 8 bits.')
    raw = np.packbits(decoded).tobytes()
    return raw, bool(crc_ok)


def embed_text(video: str, message: str, passphrase: str, output_dir: str,
               *, frames: int = 32, size: int = 192, bpf: int = 50,
               step: float = 256., codec: str | None = None, crf: int = 25,
               interleaver: str = 'frame_diverse', decoder: str = 'confidence',
               progress=None) -> dict:
    step = float(step)  # numpy uint8 arithmetic must use a float step to avoid overflow
    _validate_settings(frames, size, bpf, step)
    if interleaver not in INTERLEAVERS or decoder not in DECODERS:
        raise ValueError('Invalid interleaving or decoding method')
    if codec is not None and codec not in ('libx264', 'libx265'):
        raise ValueError('Unsupported codec')
    if not (0 <= crf <= 51):
        raise ValueError('CRF must be 0–51.')
    path = Path(video).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f'Video not found: {path}')
    key = _key(passphrase)
    data = message.encode('utf-8')
    if not data:
        raise ValueError('Enter a non-empty text message.')
    out = Path(output_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    if progress: progress('Decoding input and preparing Y frames...')
    cover = decode_video_y(path, frames, size, size, 'ffmpeg')
    nframes = int(len(cover))
    physical = nframes * bpf
    available = capacity(physical, 'rep5')
    bits = np.unpackbits(np.frombuffer(data, dtype=np.uint8)).copy()
    if len(bits) > available:
        raise ValueError(f'Message is {len(data)} UTF-8 bytes, but this clip can carry at most {available // 8} complete UTF-8 bytes ({available} bits).')
    # Padding in encode_packet is deterministically derived from a fixed experiment
    # seed, but it carries no user data. The key determines interleaving/sites.
    tx, _, _, _ = encode_packet_v2(bits, key, nframes, bpf, interleaver, seed=7)
    if progress: progress('Applying scalar 8x8 DCT-QIM and repetition coding...')
    stego = core.qim_embed(cover, tx, key, step=step)
    psnr = float(metrics.psnr(cover, stego))
    tag = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f')
    base = f'{_safe_stem(path.name)}_{tag}'
    lossless_path = out / f'{base}_stego_ffv1.mkv'
    meta = {'format': MAGIC, 'source_name': path.name,
            'frames': nframes, 'size': size, 'bpf': bpf,
            'physical_bits': physical, 'message_bits': int(len(bits)),
            'step': float(step), 'coding': 'rep5',
            'interleaver': interleaver, 'decoder': decoder,
            'note': 'Contains parameters and message LENGTH only; no key or message. Receiver must have matching key and this metadata. No encryption.'}
    uv = np.full((nframes, size * size // 2), 128, dtype=np.uint8)
    if progress: progress('Writing lossless FFV1 stego video...')
    write_ffv1(str(lossless_path), stego, uv, 24, ffmpeg='ffmpeg')
    meta_path = lossless_path.with_suffix('.json')
    meta_path.write_text(json.dumps(meta, indent=2), encoding='utf-8')
    if progress: progress('Verifying lossless file extraction and CRC...')
    recovered, crc_ok = _roundtrip_decode(lossless_path, meta, key)
    if not crc_ok or recovered != data:
        raise RuntimeError('Lossless FFV1 check failed. Try a larger QIM step or a different source video.')
    result = {'lossless_video': str(lossless_path), 'metadata': str(meta_path),
              'embedding_psnr_db': round(psnr, 3), 'lossless_crc_ok': True,
              'message_bytes': len(data), 'max_message_bytes': available // 8,
              'physical_bits': physical,
              'interleaver': interleaver, 'decoder': decoder}
    if codec:
        attacked_path = out / f'{base}_compressed_{codec}_crf{crf}.mkv'
        if progress: progress(f'Compressing using {codec} CRF {crf} and verifying CRC...')
        encode_attack(stego, attacked_path, codec, crf, 'ffmpeg')
        attacked_path.with_suffix('.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
        compressed_data, compressed_crc = _roundtrip_decode(attacked_path, meta, key)
        result.update(compressed_video=str(attacked_path),
                      compressed_crc_ok=compressed_crc,
                      compressed_message_exact=(compressed_crc and compressed_data == data))
    return result


def extract_text(video: str, metadata_file: str, passphrase: str, progress=None) -> dict:
    key = _key(passphrase)
    video_path = Path(video).expanduser().resolve()
    meta_path = Path(metadata_file).expanduser().resolve()
    if not video_path.is_file():
        raise FileNotFoundError(f'Video not found: {video_path}')
    if not meta_path.is_file():
        raise FileNotFoundError(f'Metadata not found: {meta_path}')
    meta = json.loads(meta_path.read_text(encoding='utf-8'))
    if meta.get('format') != MAGIC or meta.get('coding') != 'rep5':
        raise ValueError('This is not a recognized GUI repetition-code sidecar.')
    # Backward compatibility: older sidecars lack these two fields.
    if meta.get('interleaver', 'random') not in INTERLEAVERS or meta.get('decoder', 'majority') not in DECODERS:
        raise ValueError('Unsupported interleaver or decoder in metadata.')
    _validate_settings(meta['frames'], meta['size'], meta['bpf'], meta['step'])
    if (meta['physical_bits'] != meta['frames'] * meta['bpf'] or
        meta['message_bits'] <= 0 or meta['message_bits'] % 8 or
        meta['message_bits'] > capacity(meta['physical_bits'], 'rep5')):
        raise ValueError('Metadata bit lengths are inconsistent.')
    if progress: progress('Reading video and extracting keyed DCT bits...')
    data, crc_ok = _roundtrip_decode(video_path, meta, key)
    return {'crc_ok': crc_ok, 'text': data.decode('utf-8', errors='replace') if crc_ok else '',
            'bytes': len(data),
            'warning': '' if crc_ok else 'CRC-32 FAILED: key may be wrong or video may be too compressed. Message is not displayed.'}
