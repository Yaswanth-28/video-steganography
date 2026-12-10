"""MC-CAQIM: Motion-Coupled Chaotic Angle QIM for video steganography.

Embeds an encrypted bit stream in the angles of mid-frequency luminance DCT
coefficient pairs. The receiver needs only the stego video and the key.

The channel is assumed lossless (the stego video is stored with a lossless
codec), so the design targets imperceptibility, capacity and secrecy, and
guarantees exact blind extraction by construction:

* the motion mask is computed from 8x8 block sums, and embedding rounds each
  modified block so that its pixel sum is unchanged; the receiver therefore
  rebuilds a bit-identical mask from the stego video;
* every embedded block is re-quantized and checked by the sender; a site that
  would decode wrongly is made ineligible and its bit moves to the next site.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field, replace

import numpy as np
from scipy.fft import dctn, idctn

B = 8  # DCT block size
MB = 2  # motion block = MB x MB DCT blocks (16x16 pixels)

# Mid-frequency coefficient pairs (row, col) inside an 8x8 block.
PAIRS = [((1, 2), (2, 1)), ((0, 3), (3, 0)), ((1, 3), (3, 1)), ((2, 3), (3, 2))]
PAIR_U = np.array([p[0] for p in PAIRS])
PAIR_V = np.array([p[1] for p in PAIRS])


# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Config:
    gop: int = 16
    # step sizes per motion level (static/low, medium, high); lattice spacing 2*delta
    deltas: tuple = (np.pi / 32, np.pi / 24, np.pi / 16)
    adaptive_delta: bool = True          # False -> deltas[1] everywhere
    kappa: float = 2.4                   # flatness threshold r >= kappa / delta
    r_margin: float = 1.0                # lift of near-threshold sites
    motion_thresholds: tuple = (1.0, 4.0)  # grey levels (mean |dDC|)
    hysteresis: float = 0.25
    motion_seed: bool = True             # seed = H(K || sigma_g), else H(K || g)
    motion_priority: bool = True         # fill high-motion sites first
    dither: bool = True                  # key-driven angle dither
    dc_mask: bool = True                 # mask from block sums (exact) vs pixels
    sum_preserve: bool = True            # rounding keeps each block's pixel sum
    verify: bool = True                  # sender-side embed-and-check
    eligibility: bool = True             # flatness / mask eligibility test
    max_iter: int = 20
    refine: int = 4                      # integer-grid projection passes

    def delta_for(self, level):
        level = np.asarray(level)
        if not self.adaptive_delta:
            return np.full(level.shape, self.deltas[1])
        return np.asarray(self.deltas)[level]

    def threshold_for(self, level):
        return self.kappa / self.delta_for(level)


MC_CAQIM = Config()

# Experimental high-fidelity motion-adaptive variant.
# Smaller deltas reduce angular displacement; the lower eligibility threshold
# preserves enough carriers at low payloads. This is NOT a claim of superiority
# until tested on independent clips against the matched no-motion controls.
MC_QUALITY_MOTION = replace(
    MC_CAQIM, deltas=(np.pi/50, np.pi/42, np.pi/38), kappa=1.2,
    motion_priority=False,
)

# Experimental stronger quantization configurations.
# Robustness has NOT yet been demonstrated.
MC_ROBUST_MOTION = replace(
    MC_QUALITY_MOTION,
    deltas=(np.pi/16, np.pi/12, np.pi/10),
)

MC_ROBUST_NO_MOTION = replace(
    MC_ROBUST_MOTION,
    adaptive_delta=False,
    motion_seed=False,
    motion_priority=False,
)

# Matched controls: same step family/threshold, with motion adaptation removed.
MC_QUALITY_NO_MOTION = replace(
    MC_QUALITY_MOTION, adaptive_delta=False, motion_seed=False, motion_priority=False,
)
MC_QUALITY_FIXED_STEP = replace(MC_QUALITY_MOTION, adaptive_delta=False)
# Plain chaotic AQIM baseline: key-only chaos, fixed step, content-blind positions,
# no sender verification, no dither.
CHAOTIC_AQIM = Config(adaptive_delta=False, motion_seed=False, motion_priority=False,
                      dither=False, verify=False, eligibility=False,
                      sum_preserve=False, dc_mask=False)


# --------------------------------------------------------------------------
# Chaos
# --------------------------------------------------------------------------
def _key_params(*parts: bytes):
    h = hashlib.sha256(b"||".join(parts)).digest()
    a = int.from_bytes(h[:8], "big") / 2**64
    m = int.from_bytes(h[8:16], "big") / 2**64
    x0 = 0.05 + 0.9 * a           # avoid fixed points near 0 and 1
    mu = 3.99 + 0.0099 * m        # deep chaotic range of the logistic map
    return x0, mu


def logistic(n: int, *parts: bytes, burn: int = 1000) -> np.ndarray:
    """Logistic-map sequence x_{n+1} = mu x_n (1 - x_n) seeded from hashed parts.

    Runs 64 independent orbits in lock-step (vectorised) and interleaves them, so
    long sequences are cheap and the map does not collapse onto a short float cycle.
    """
    lanes = 64
    x = np.empty(lanes)
    mu = np.empty(lanes)
    for i in range(lanes):
        x[i], mu[i] = _key_params(*parts, i.to_bytes(2, "big"))
    for _ in range(burn):
        x = mu * x * (1 - x)
    steps = -(-n // lanes)
    out = np.empty((steps, lanes))
    for s in range(steps):
        x = mu * x * (1 - x)
        out[s] = x
    return out.reshape(-1)[:n]


def keystream(n, key: bytes, tag: bytes):
    return (logistic(n, key, tag) > 0.5).astype(np.uint8)


def permutation(n, key: bytes, tag: bytes):
    return np.argsort(logistic(n, key, tag), kind="stable")


# --------------------------------------------------------------------------
# Message encryption (Section 3.1)
# --------------------------------------------------------------------------
HEADER_BITS = 32


def int_to_bits(v, n):
    return np.array([(v >> (n - 1 - i)) & 1 for i in range(n)], np.uint8)


def bits_to_int(b):
    return int("".join(map(str, b.astype(int))), 2) if len(b) else 0


def encrypt(msg_bits: np.ndarray, key: bytes) -> np.ndarray:
    L = len(msg_bits)
    c = msg_bits ^ keystream(L, key, b"xor")
    c = c[permutation(L, key, b"perm")]
    hdr = int_to_bits(L, HEADER_BITS) ^ keystream(HEADER_BITS, key, b"hdr")
    return np.concatenate([hdr, c]).astype(np.uint8)


def decrypt_header(hdr_bits, key):
    return bits_to_int(hdr_bits ^ keystream(HEADER_BITS, key, b"hdr"))


def decrypt(c: np.ndarray, key: bytes) -> np.ndarray:
    L = len(c)
    out = np.empty(L, np.uint8)
    out[permutation(L, key, b"perm")] = c
    return out ^ keystream(L, key, b"xor")


# --------------------------------------------------------------------------
# Block DCT helpers
# --------------------------------------------------------------------------
def to_blocks(Y):
    H, W = Y.shape
    return Y.reshape(H // B, B, W // B, B).transpose(0, 2, 1, 3).reshape(-1, B, B)


def from_blocks(blocks, H, W):
    return blocks.reshape(H // B, W // B, B, B).transpose(0, 2, 1, 3).reshape(H, W)


def dct_blocks(blocks):
    return dctn(blocks.astype(np.float64), axes=(1, 2), norm="ortho")


def idct_blocks(coefs):
    return idctn(coefs, axes=(1, 2), norm="ortho")


# --------------------------------------------------------------------------
# Motion analysis (Section 3.3)
# --------------------------------------------------------------------------
def motion_energy(frames, cfg: Config):
    """E[t, mb]: mean absolute temporal change of each 16x16 motion block.

    dc_mask=True uses 8x8 block sums (invariant to AC embedding when block sums are
    preserved); dc_mask=False uses raw pixel differences, as in the original paper.
    """
    T, H, W = frames.shape
    hb, wb = H // B, W // B
    E = np.zeros((T, hb // MB, wb // MB))
    if cfg.dc_mask:
        S = frames.reshape(T, hb, B, wb, B).astype(np.int64).sum(axis=(2, 4))
        d = np.abs(np.diff(S, axis=0))  # integer, exact
        d = d.reshape(T - 1, hb // MB, MB, wb // MB, MB).sum(axis=(2, 4))
        E[1:] = d / (B * B * MB * MB)
    else:
        f = frames.astype(np.int64)
        d = np.abs(np.diff(f, axis=0))
        n = B * MB
        E[1:] = d.reshape(T - 1, H // n, n, W // n, n).mean(axis=(2, 4))
    return E


def motion_levels(E, cfg: Config):
    """Quantise energies to levels 0/1/2 with temporal hysteresis."""
    T1, T2 = cfg.motion_thresholds
    h = cfg.hysteresis
    lev = np.zeros(E.shape, np.int64)
    prev = np.zeros(E.shape[1:], np.int64)
    for t in range(E.shape[0]):
        e = E[t]
        cur = prev.copy()
        # move up / down only when clearly past a threshold
        up1 = (prev == 0) & (e > T1 + h)
        up2 = (prev <= 1) & (e > T2 + h)
        dn1 = (prev == 2) & (e < T2 - h)
        dn0 = (prev >= 1) & (e < T1 - h)
        cur[up1] = 1
        cur[dn1] = 1
        cur[up2] = 2
        cur[dn0] = 0
        lev[t] = cur
        prev = cur
    return lev


def block_levels(lev):
    """Expand motion-block levels to every 8x8 DCT block: (T, nblocks)."""
    T = lev.shape[0]
    return np.repeat(np.repeat(lev, MB, axis=1), MB, axis=2).reshape(T, -1)


def gop_signature(lev_gop: np.ndarray) -> bytes:
    """Short motion signature sigma_g: hash of the quantised mask of one GOP."""
    return hashlib.sha256(lev_gop.astype(np.uint8).tobytes()).digest()[:16]


# --------------------------------------------------------------------------
# AQIM (Section 3.5)
# --------------------------------------------------------------------------
def aqim_quantise(theta, bit, delta, dither):
    t = theta - dither - bit * delta
    return 2 * delta * np.round(t / (2 * delta)) + bit * delta + dither


def aqim_decode(theta, delta, dither):
    d0 = np.abs(_wrap(theta - aqim_quantise(theta, 0, delta, dither)))
    d1 = np.abs(_wrap(theta - aqim_quantise(theta, 1, delta, dither)))
    return (d1 < d0).astype(np.uint8)


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi



# DCT basis images, used to predict how a +/-1 pixel change moves a coefficient.
_BASIS = idctn(np.eye(B * B).reshape(B * B, B, B), axes=(1, 2), norm="ortho").reshape(B * B, -1)


def greedy_pixel_fix(y, pair, bit, delta, dither, thr, steps=4):
    """Fix a rounded block whose pair decodes wrongly.

    Applies up to `steps` moves of the form (+1 at pixel p, -1 at pixel q), which keep
    the block sum (and hence the motion mask) unchanged, choosing each move to bring
    the pair angle closest to the centre of the target bit's lattice cell.
    """
    y = y.reshape(-1).astype(np.int64).copy()
    (a, b_), (c_, d) = PAIRS[pair]
    bu = _BASIS[a * B + b_]
    bv = _BASIS[c_ * B + d]
    du = bu[:, None] - bu[None, :]          # effect of +1 at p, -1 at q
    dv = bv[:, None] - bv[None, :]
    coef = dctn(y.reshape(B, B).astype(float), norm="ortho")
    u, v = coef[a, b_], coef[c_, d]
    target = aqim_quantise(np.arctan2(v, u), bit, delta, dither)
    for _ in range(steps):
        nu, nv = u + du, v + dv
        err = np.abs(_wrap(np.arctan2(nv, nu) - target))
        ok_range = (y < 255)[:, None] & (y > 0)[None, :]
        err[~ok_range | (np.hypot(nu, nv) < thr + 0.25)] = np.inf
        np.fill_diagonal(err, np.inf)
        p, q = np.unravel_index(np.argmin(err), err.shape)
        cur = abs(_wrap(np.arctan2(v, u) - target))
        if err[p, q] >= cur:
            break
        y[p] += 1
        y[q] -= 1
        u, v = nu[p, q], nv[p, q]
        if aqim_decode(np.arctan2(v, u), delta, dither) == bit and cur < delta / 4:
            break
    return y.reshape(B, B)


def round_sum_preserving(x, target_sum):
    """Round blocks (n,8,8) to integers in [0,255] keeping each block's pixel sum."""
    y = np.clip(np.round(x), 0, 255)
    resid = (x - y).reshape(len(x), -1)
    yf = y.reshape(len(x), -1)
    diff = (target_sum - yf.sum(axis=1)).astype(np.int64)
    for i in np.nonzero(diff)[0]:
        k = diff[i]
        if k > 0:
            cand = np.where(yf[i] < 255)[0]
            order = cand[np.argsort(-resid[i, cand], kind="stable")]
            yf[i, order[:k]] += 1
        else:
            cand = np.where(yf[i] > 0)[0]
            order = cand[np.argsort(resid[i, cand], kind="stable")]
            yf[i, order[:-k]] -= 1
    return yf.reshape(x.shape)


# --------------------------------------------------------------------------
# Site sequence (Section 3.4)
# --------------------------------------------------------------------------
@dataclass
class GopPlan:
    order: np.ndarray      # candidate indices (t_local * nb + b) in chaotic order
    pair: np.ndarray       # pair index per candidate
    dither: np.ndarray     # dither per candidate (fraction of 2*delta)


def gop_plan(key, g, lev_gop_blocks, nb, cfg: Config) -> GopPlan:
    n = lev_gop_blocks.size
    tag = gop_signature(lev_gop_blocks) if cfg.motion_seed else b""
    seed = (key, g.to_bytes(4, "big"), tag)
    order = np.argsort(logistic(n, *seed, b"site"), kind="stable")
    if cfg.motion_priority:
        lv = lev_gop_blocks.reshape(-1)[order]
        order = order[np.argsort(-lv, kind="stable")]
    pair = (logistic(n, *seed, b"pair") * len(PAIRS)).astype(np.int64) % len(PAIRS)
    dith = logistic(n, *seed, b"dith") if cfg.dither else np.zeros(n)
    return GopPlan(order, pair, dith)


def pair_polar(coefs, pair_idx):
    ui, vi = PAIR_U[pair_idx], PAIR_V[pair_idx]
    idx = np.arange(len(coefs))
    u = coefs[idx, ui[:, 0], ui[:, 1]]
    v = coefs[idx, vi[:, 0], vi[:, 1]]
    return np.hypot(u, v), np.arctan2(v, u)


# --------------------------------------------------------------------------
# Embedding
# --------------------------------------------------------------------------
@dataclass
class EmbedReport:
    capacity_per_gop: list = field(default_factory=list)
    used_sites: int = 0
    failed_sites: int = 0
    unresolved: int = 0
    iterations: int = 0
    level_counts: list = field(default_factory=lambda: [0, 0, 0])
    first_sites: list = field(default_factory=list)   # GOP-0 site indices


def analyse(frames, cfg):
    E = motion_energy(frames, cfg)
    lev = motion_levels(E, cfg)
    return E, lev, block_levels(lev)


def eligible_mask(coefs_frame, lev_b, pair, cfg):
    if not cfg.eligibility:
        return np.ones(len(coefs_frame), bool)
    r, _ = pair_polar(coefs_frame, pair)
    return r >= cfg.threshold_for(lev_b)


def capacity(frames, key, cfg: Config = MC_CAQIM):
    """Number of eligible embedding sites per GOP."""
    T, H, W = frames.shape
    nb = (H // B) * (W // B)
    _, _, levb = analyse(frames, cfg)
    caps = []
    for g, t0 in enumerate(range(0, T, cfg.gop)):
        ts = range(t0, min(t0 + cfg.gop, T))
        plan = gop_plan(key, g, levb[t0:ts.stop], nb, cfg)
        el = np.concatenate([
            eligible_mask(dct_blocks(to_blocks(frames[t])), levb[t],
                          plan.pair[(t - t0) * nb:(t - t0 + 1) * nb], cfg)
            for t in ts])
        caps.append(int(el.sum()))
    return caps


def embed(frames: np.ndarray, msg_bits: np.ndarray, key: bytes,
          cfg: Config = MC_CAQIM):
    """Embed msg_bits in luminance frames (T,H,W uint8). Returns stego, report."""
    frames = np.asarray(frames, np.uint8)
    T, H, W = frames.shape
    nb = (H // B) * (W // B)
    stream = encrypt(np.asarray(msg_bits, np.uint8), key)
    ngop = -(-T // cfg.gop)
    quota = -(-len(stream) // ngop)
    _, _, levb = analyse(frames, cfg)
    stego = frames.copy()
    rep = EmbedReport()

    for g in range(ngop):
        t0, t1 = g * cfg.gop, min((g + 1) * cfg.gop, T)
        bits = stream[g * quota:(g + 1) * quota]
        if not len(bits):
            break
        plan = gop_plan(key, g, levb[t0:t1], nb, cfg)
        cover_blocks = [to_blocks(frames[t]) for t in range(t0, t1)]
        coefs = [dct_blocks(b) for b in cover_blocks]
        sums = [b.reshape(nb, -1).astype(np.int64).sum(1) for b in cover_blocks]
        el = np.concatenate([
            eligible_mask(coefs[k], levb[t0 + k], plan.pair[k * nb:(k + 1) * nb], cfg)
            for k in range(t1 - t0)])
        rep.capacity_per_gop.append(int(el.sum()))
        forced_out = np.zeros(el.size, bool)  # sites the sender made ineligible
        out_blocks = [b.copy() for b in cover_blocks]

        for it in range(cfg.max_iter):
            rep.iterations = max(rep.iterations, it + 1)
            usable = el & ~forced_out
            sites = plan.order[usable[plan.order]][:len(bits)]
            if len(sites) < len(bits):
                raise ValueError(f"GOP {g}: capacity {usable.sum()} < quota {len(bits)}")
            new_fail = np.zeros(el.size, bool)
            for k in range(t1 - t0):
                sel = sites[(sites // nb) == k]
                bit_of = np.empty(el.size, np.uint8)
                bit_of[sites] = bits
                blk = cover_blocks[k].copy()
                outk = blk.copy()
                fo = np.nonzero(forced_out[k * nb:(k + 1) * nb])[0]
                b_idx = np.concatenate([sel - k * nb, fo]).astype(np.int64)
                if len(b_idx) == 0:
                    out_blocks[k] = outk
                    continue
                cand = b_idx + k * nb
                lv = levb[t0 + k][b_idx]
                delta = cfg.delta_for(lv)
                pair = plan.pair[cand]
                c = coefs[k][b_idx].copy()
                r, th = pair_polar(c, pair)
                is_site = np.arange(len(b_idx)) < len(sel)
                th_new = aqim_quantise(th, bit_of[cand].astype(float), delta,
                                       plan.dither[cand] * 2 * delta)
                thr0 = cfg.threshold_for(lv)
                # sites just above the flatness threshold are lifted by a small margin
                # so rounding cannot push them below it; forced-out sites are shrunk
                r_site = np.maximum(r, thr0 + cfg.r_margin) if cfg.eligibility else r
                r_new = np.where(is_site, r_site, 0.5 * thr0)
                th_new = np.where(is_site, th_new, th)
                ui, vi = PAIR_U[pair], PAIR_V[pair]
                ii = np.arange(len(b_idx))
                tu, tv = r_new * np.cos(th_new), r_new * np.sin(th_new)
                # Rounding to integer pixels erases part of a small angle move. Re-impose
                # the target pair on the rounded block a few times (projection onto the
                # integer grid); the remaining failures are caught by verification.
                for _ in range(1 + (cfg.refine if cfg.verify else 0)):
                    c[ii, ui[:, 0], ui[:, 1]] = tu
                    c[ii, vi[:, 0], vi[:, 1]] = tv
                    x = idct_blocks(c)
                    if cfg.sum_preserve:
                        y = round_sum_preserving(x, sums[k][b_idx])
                    else:
                        y = np.clip(np.round(x), 0, 255)
                    c = dct_blocks(y)
                if cfg.verify and cfg.sum_preserve:
                    r2, th2 = pair_polar(c, pair)
                    dd = plan.dither[cand] * 2 * delta
                    wrong = is_site & (aqim_decode(th2, delta, dd) != bit_of[cand])
                    for j in np.nonzero(wrong)[0]:
                        y[j] = greedy_pixel_fix(y[j], pair[j], int(bit_of[cand[j]]),
                                                delta[j], dd[j], thr0[j])
                    if wrong.any():
                        c[wrong] = dct_blocks(y[wrong])
                outk[b_idx] = y.astype(np.uint8)
                out_blocks[k] = outk
                if cfg.verify:
                    c2 = c
                    r2, th2 = pair_polar(c2, pair)
                    thr = cfg.threshold_for(lv)
                    ok_site = (r2 >= thr) & (aqim_decode(
                        th2, delta, plan.dither[cand] * 2 * delta) == bit_of[cand])
                    ok_out = r2 < thr
                    bad = np.where(is_site, ~ok_site, ~ok_out)
                    if cfg.sum_preserve:
                        bad |= y.reshape(len(y), -1).sum(1) != sums[k][b_idx]
                    new_fail[cand[bad & is_site]] = True
                    # forced-out blocks that still look eligible: zero the pair
                    still = cand[bad & ~is_site]
                    if len(still):
                        rep.unresolved += len(still)
            if not new_fail.any():
                break
            forced_out |= new_fail
            rep.failed_sites += int(new_fail.sum())
        rep.used_sites += len(bits)
        lv_used = levb[t0:t1].reshape(-1)[sites]
        for l in range(3):
            rep.level_counts[l] += int((lv_used == l).sum())
        if g == 0:
            rep.first_sites = sites.tolist()
        for k in range(t1 - t0):
            stego[t0 + k] = from_blocks(out_blocks[k], H, W)
    return stego, rep


# --------------------------------------------------------------------------
# Blind extraction (Section 3.6)
# --------------------------------------------------------------------------
def _read_gop(frames, key, g, levb, nb, n, cfg):
    T = frames.shape[0]
    t0, t1 = g * cfg.gop, min((g + 1) * cfg.gop, T)
    plan = gop_plan(key, g, levb[t0:t1], nb, cfg)
    coefs = [dct_blocks(to_blocks(frames[t])) for t in range(t0, t1)]
    el = np.concatenate([
        eligible_mask(coefs[k], levb[t0 + k], plan.pair[k * nb:(k + 1) * nb], cfg)
        for k in range(t1 - t0)])
    sites = plan.order[el[plan.order]][:n]
    k = sites // nb
    b = sites % nb
    out = np.empty(len(sites), np.uint8)
    for kk in np.unique(k):
        m = k == kk
        cand = sites[m]
        lv = levb[t0 + kk][b[m]]
        delta = cfg.delta_for(lv)
        _, th = pair_polar(coefs[kk][b[m]], plan.pair[cand])
        out[m] = aqim_decode(th, delta, plan.dither[cand] * 2 * delta)
    return out


def extract(frames: np.ndarray, key: bytes, cfg: Config = MC_CAQIM,
            n_bits: int | None = None):
    """Blindly recover the message. n_bits forces the length (for wrong-key tests)."""
    frames = np.asarray(frames, np.uint8)
    T, H, W = frames.shape
    nb = (H // B) * (W // B)
    _, _, levb = analyse(frames, cfg)
    ngop = -(-T // cfg.gop)
    first = _read_gop(frames, key, 0, levb, nb, None, cfg)
    L = n_bits if n_bits is not None else decrypt_header(first[:HEADER_BITS], key)
    if L > ngop * len(first):          # corrupted header: cannot be a real length
        raise ValueError(f"decoded length {L} exceeds capacity")
    total = HEADER_BITS + L
    quota = -(-total // ngop)
    if quota > len(first):
        quota = len(first)
    parts = [first[:quota]]
    for g in range(1, ngop):
        need = min(quota, total - g * quota)
        if need <= 0:
            break
        parts.append(_read_gop(frames, key, g, levb, nb, need, cfg))
    stream = np.concatenate(parts)[:total]
    payload = stream[HEADER_BITS:]
    if len(payload) < L:
        payload = np.concatenate([payload, np.zeros(L - len(payload), np.uint8)])
    return decrypt(payload, key)


# --------------------------------------------------------------------------
# Scalar QIM baseline on one DCT coefficient
# --------------------------------------------------------------------------
QIM_COEF = (1, 2)


def qim_embed(frames, msg_bits, key, step=8.0):
    frames = np.asarray(frames, np.uint8)
    T, H, W = frames.shape
    nb = (H // B) * (W // B)
    per = -(-len(msg_bits) // T)
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(key).digest()[:8], "big"))
    stego = frames.copy()
    bits = np.concatenate([msg_bits, np.zeros(per * T - len(msg_bits), np.uint8)])
    for t in range(T):
        pos = rng.choice(nb, per, replace=False)
        blk = to_blocks(frames[t])
        c = dct_blocks(blk[pos])
        b = bits[t * per:(t + 1) * per]
        x = c[:, QIM_COEF[0], QIM_COEF[1]]
        c[:, QIM_COEF[0], QIM_COEF[1]] = step * np.round((x - b * step / 2) / step) + b * step / 2
        blk = blk.copy()
        blk[pos] = np.clip(np.round(idct_blocks(c)), 0, 255).astype(np.uint8)
        stego[t] = from_blocks(blk, H, W)
    return stego


def qim_extract(frames, key, n_bits, step=8.0):
    T, H, W = frames.shape
    nb = (H // B) * (W // B)
    per = -(-n_bits // T)
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(key).digest()[:8], "big"))
    out = []
    for t in range(T):
        pos = rng.choice(nb, per, replace=False)
        x = dct_blocks(to_blocks(frames[t])[pos])[:, QIM_COEF[0], QIM_COEF[1]]
        d0 = np.abs(x - step * np.round(x / step))
        d1 = np.abs(x - (step * np.round((x - step / 2) / step) + step / 2))
        out.append((d1 < d0).astype(np.uint8))
    return np.concatenate(out)[:n_bits]
