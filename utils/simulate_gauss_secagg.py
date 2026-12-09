"""Client-enforced Gaussian aggregate from the TMLR share protocol.

Each coordinate is one draw y = μ + zσ. μ is the mean of the K client
values and σ is their population standard deviation (divisor K). z is the
inverse-CDF normal draw on the probability interval [tail, 1 - tail], the
same draw ``DistributionAggregator`` uses. The default tail 0.35 keeps z
inside ±τ, τ = √2 erfinv(1 - 2·tail) ≈ 0.385.

What the server sees is different from a sum. Clients secret-share the sum
S = Σ x_i and the sum of squares Q = Σ x_i² with pairwise masks that cancel,
square S with one Beaver product, and form shares of the variance

    V = Q / K - S² / K².

z comes from seeds the clients exchange on the sealed channel. Two ways
then open y = S/K + zσ.

All-to-all keeps σ shared. √V is a fixed number of Heron steps on those
shares. Division by a shared denominator follows the masked-quotient step:
open only D·r, then divide the shares of N·r by that opened value. Each
client uploads one additive share of y. The server adds those shares and
decodes once. One coordinate is about 65 all-to-all openings.

Client aggregator (section 6.4) hashes that same seed and picks one client.
Every other client sends its masked weights [S]_i and its masked squares
[Q]_i to the chosen client. That client sums them, computes μ = S/K and
V = Q/K − S²/K², takes the square root, draws z, and forwards y. There is
no Beaver product and no shared variance. The server receives y and does
not receive μ, σ, z, or a client update. The chosen client does see μ and σ.

Two details of that writeup do not produce μ + zσ on their own:

- The Beaver formulas are written for two parties. For K parties the opened
  cross term is added to exactly one share. Adding it on every share, or on
  none, does not return the product.
- A finite Heron iteration from a public positive start does not return 0
  when V is 0. With fixed-point rounding it gets stuck at one unit in the
  last place, so an agreement coordinate would not open μ. Clients detect
  exact zero from a sealed product V·r (r ≠ 0) and set the σ shares to 0.
  That opening stays off the server channel. Raw inversion in a prime field
  is not the real division in the quotient step; the shares are integers
  and the quotient is ordinary rounding division.

Shares sum over the integers, at fixed point 1/SCALE. This file checks the
values of that protocol. It is not a production MPC library: a relay that
is given the client keys can read every sealed payload.
"""
from __future__ import annotations

import hashlib
import math
import random
from dataclasses import dataclass, field
from decimal import Decimal, ROUND_HALF_UP, localcontext
from fractions import Fraction

import numpy as np

# Fixed point. Twelve decimals is enough that the demo values are exact and
# that a variance of a perfect square (0.012², 100², ...) survives Heron.
SCALE = 10**12
TAIL = 0.35
# Public Heron start, independent of the data. 32 steps reaches √V for every
# variance this fixed point can represent, from about 1e-12 up to 1e16.
HERON_ITERS = 32
G0 = 1
MASK = 2**128
# Prime used only to show that a field inverse is not real division.
P = 2**61 - 1
MASTER = b"gauss-secagg-demo-v1"

# Rows are clients, columns are coordinates.
# 0: one client carries the value, the other four are exact zeros.
# 1: constant ±C around a small imprint.
# 2: every client sent the same value, so σ = 0 and y = μ.
# 3: ordinary close values.
CLIENTS = (
    ("0.03", "0.03", "1", "0.50"),
    ("0", "100", "1", "0.40"),
    ("0", "100", "1", "0.60"),
    ("0", "-100", "1", "0.55"),
    ("0", "-100", "1", "0.45"),
)
COORD_NAMES = ("1-sparse", "pm-C decoy", "agreement", "close")
# Published opening of this demo under MASTER, before this script kept μ and σ shared.
PUBLISHED_Y = (0.0029042107, 30.6108006194, 1.0, 0.4784188573)


def round_div(num: int, den: int) -> int:
    """round(num / den), halves toward +∞. Exact for either sign of den."""
    if den == 0:
        raise ZeroDivisionError("division by zero")
    if den < 0:
        num, den = -num, -den
    quot, rem = divmod(num, den)
    if 2 * rem >= den:
        quot += 1
    return quot


def encode(value) -> int:
    """Fixed-point encoding. Strings and Decimals stay in decimal; floats of z use binary."""
    if isinstance(value, Fraction):
        scaled = value * SCALE
        return round_div(scaled.numerator, scaled.denominator)
    if isinstance(value, float):
        return encode(Fraction(value))
    if not isinstance(value, Decimal):
        value = Decimal(str(value))
    scaled = value * SCALE
    sign = -1 if scaled < 0 else 1
    whole = int(abs(scaled).to_integral_value(rounding=ROUND_HALF_UP))
    return sign * whole


def local_square(x: int) -> int:
    """round(x² / SCALE). Local: each client knows its own x."""
    return round_div(x * x, SCALE)


def erfinv(y: float) -> float:
    """Inverse error function. Newton on math.erf, accurate on the tail band."""
    if y == 0.0:
        return 0.0
    x = 0.0
    scale = 2.0 / math.sqrt(math.pi)
    for _ in range(16):
        deriv = scale * math.exp(-x * x)
        x -= (math.erf(x) - y) / deriv
    return x


def truncated_z(uniforms: np.ndarray, tail: float) -> np.ndarray:
    """Map U(0, 1) draws to N(0, 1) truncated to probability [tail, 1 - tail]."""
    out = np.empty(uniforms.shape[0], dtype=np.float64)
    width = 1.0 - 2.0 * tail
    sqrt2 = math.sqrt(2.0)
    for i, raw in enumerate(uniforms):
        u = float(raw) * width + tail
        out[i] = sqrt2 * erfinv(2.0 * u - 1.0)
    return out


def z_bound(tail: float) -> float:
    return math.sqrt(2.0) * erfinv(1.0 - 2.0 * tail)


def client_key(cid: int) -> bytes:
    return hashlib.sha256(b"key|" + MASTER + cid.to_bytes(2, "little")).digest()


def client_seed(cid: int) -> bytes:
    return hashlib.sha256(b"seed|" + MASTER + cid.to_bytes(2, "little")).digest()


def nonce_for(label: str, src: int, dst: int) -> bytes:
    raw = f"{label}|{src}|{dst}".encode()
    return hashlib.sha256(MASTER + raw).digest()[:16]


def _seal(dst_key: bytes, nonce: bytes, payload: bytes) -> bytes:
    stream = hashlib.shake_256(dst_key + nonce).digest(len(payload))
    return nonce + bytes(a ^ b for a, b in zip(payload, stream))


def _open(dst_key: bytes, blob: bytes) -> bytes:
    nonce, body = blob[:16], blob[16:]
    stream = hashlib.shake_256(dst_key + nonce).digest(len(body))
    return bytes(a ^ b for a, b in zip(body, stream))


def pack_ints(values: list[int]) -> bytes:
    parts = []
    for value in values:
        length = max(1, (int(value).bit_length() + 8) // 8)
        raw = int(value).to_bytes(length, "big", signed=True)
        parts.append(len(raw).to_bytes(2, "little") + raw)
    return b"".join(parts)


def unpack_ints(payload: bytes) -> list[int]:
    out = []
    index = 0
    while index < len(payload):
        length = int.from_bytes(payload[index : index + 2], "little")
        index += 2
        out.append(int.from_bytes(payload[index : index + length], "big", signed=True))
        index += length
    return out


@dataclass
class RelayMessage:
    src: int
    dst: int
    label: str
    blob: bytes


@dataclass
class Server:
    """Relay mailbox. Plaintext delivery accepts only shares of y."""

    relayed: list[RelayMessage] = field(default_factory=list)
    y_shares: list[list[int]] = field(default_factory=list)
    y_from: list[int | None] = field(default_factory=list)
    opened_names: list[str] = field(default_factory=list)

    def relay(self, src: int, dst: int, label: str, blob: bytes) -> None:
        self.relayed.append(RelayMessage(src, dst, label, blob))

    def deliver_plaintext(self, name: str, share: list[int], src: int | None = None) -> None:
        if name != "y":
            raise RuntimeError(f"server was offered plaintext {name!r}; only shares of y may be opened")
        self.opened_names.append(name)
        self.y_shares.append([int(v) for v in share])
        self.y_from.append(src)

    def sum_y(self) -> list[int]:
        if not self.y_shares:
            raise RuntimeError("server has no y shares")
        width = len(self.y_shares[0])
        return [sum(share[c] for share in self.y_shares) for c in range(width)]


def joint_uniforms(seeds: list[bytes], dim: int) -> np.ndarray:
    """One U(0, 1) per coordinate from the concatenation of every client seed."""
    digest = hashlib.sha256(b"".join(seeds)).digest()
    words = [int.from_bytes(digest[i : i + 4], "little") for i in range(0, 32, 4)]
    return np.random.default_rng(words).random(dim)


def product_shares(xs, ys, a, b, c, eps: int, delta: int, cross: str) -> list[int]:
    """Beaver product. ``once`` is the n-party rule; the note writes that rule for K = 2."""
    out = [c[i] + eps * b[i] + delta * a[i] for i in range(len(xs))]
    if cross == "once":
        out[0] += eps * delta
    elif cross == "all":
        for i in range(len(out)):
            out[i] += eps * delta
    elif cross == "none":
        pass
    else:
        raise ValueError(cross)
    return out


class Protocol:
    """Clients, their keys, and the sealed openings. The server object has neither."""

    def __init__(self, k: int, server: Server, rng: random.Random):
        self.k = k
        self.server = server
        self.rng = rng
        self.keys = [client_key(i) for i in range(k)]
        self.seq = 0

    def mask(self) -> int:
        return self.rng.randrange(-MASK, MASK)

    def positive(self) -> int:
        return self.rng.randrange(1, MASK)

    def split(self, secret: int) -> list[int]:
        shares = [self.mask() for _ in range(self.k - 1)]
        shares.append(int(secret) - sum(shares))
        return shares

    def sealed_sum(self, shares: list[int], kind: str) -> int:
        """Each client sends its share to the others under their keys and sums what it opens."""
        if len(shares) != self.k:
            raise RuntimeError("share vector has the wrong width")
        self.seq += 1
        label = f"{kind}-{self.seq}"
        inboxes = [[shares[dst]] for dst in range(self.k)]
        payload_of = [pack_ints([shares[src]]) for src in range(self.k)]
        for src in range(self.k):
            for dst in range(self.k):
                if src == dst:
                    continue
                blob = _seal(self.keys[dst], nonce_for(label, src, dst), payload_of[src])
                self.server.relay(src, dst, label, blob)
                opened = unpack_ints(_open(self.keys[dst], blob))
                if opened != [shares[src]]:
                    raise RuntimeError("sealed payload did not round-trip")
                inboxes[dst].append(opened[0])
        totals = [sum(box) for box in inboxes]
        if any(total != totals[0] for total in totals):
            raise RuntimeError("clients reconstructed different openings")
        return totals[0]

    def deliver_to(self, src: int, dst: int, kind: str, values: list[int]) -> list[int]:
        """One sealed vector. Only the recipient's key opens it."""
        if src == dst:
            raise RuntimeError("a client does not send its own share")
        if not 0 <= src < self.k or not 0 <= dst < self.k:
            raise RuntimeError("client index out of range")
        self.seq += 1
        label = f"{kind}-{self.seq}"
        payload = [int(value) for value in values]
        blob = _seal(self.keys[dst], nonce_for(label, src, dst), pack_ints(payload))
        self.server.relay(src, dst, label, blob)
        opened = unpack_ints(_open(self.keys[dst], blob))
        if opened != payload:
            raise RuntimeError("sealed share did not round-trip")
        return opened

    def beaver(self, xs: list[int], ys: list[int]) -> list[int]:
        a_sec = self.mask() or 1
        b_sec = self.mask() or 1
        a = self.split(a_sec)
        b = self.split(b_sec)
        c = self.split(a_sec * b_sec)
        eps = self.sealed_sum([xs[i] - a[i] for i in range(self.k)], "eps")
        delta = self.sealed_sum([ys[i] - b[i] for i in range(self.k)], "delta")
        out = product_shares(xs, ys, a, b, c, eps, delta, "once")
        if sum(out) != sum(xs) * sum(ys):
            raise RuntimeError("Beaver product does not equal the product of the secrets")
        return out

    def div_shared(self, shares: list[int], den: int) -> list[int]:
        """Shares of round(secret / den). Residues move on the sealed channel; den is public."""
        expected = round_div(sum(shares), den)
        if den < 0:
            shares = [-s for s in shares]
            den = -den
        quotients = []
        residues = []
        for share in shares:
            quot, rem = divmod(share, den)
            quotients.append(quot)
            residues.append(rem)
        # sum(residues) = secret - den·Σ quotients, so the correction is public to the clients.
        carry, rem = divmod(self.sealed_sum(residues, "residue"), den)
        if 2 * rem >= den:
            carry += 1
        quotients[0] += carry
        if sum(quotients) != expected:
            raise RuntimeError("shared division does not equal real division")
        return quotients

    def div_secret(self, num: list[int], den: list[int]) -> list[int]:
        """Shares of round(num · SCALE / den). Opens den·r only, which is the quotient step."""
        r = self.split(self.positive())
        numer = [share * SCALE for share in self.beaver(num, r)]
        opened = self.sealed_sum(self.beaver(den, r), "den")
        out = self.div_shared(numer, opened)
        if sum(out) != round_div(sum(num) * SCALE, sum(den)):
            raise RuntimeError("masked division did not cancel r")
        return out


def fixed_moments(xs: list[int]) -> tuple[int, int]:
    """Fixed-point μ = S/K and V = Q/K − S²/K². Population divisor, same rounding as the shares."""
    k = len(xs)
    big_s = sum(xs)
    big_q = sum(local_square(x) for x in xs)
    mu = round_div(big_s, k)
    var = round_div(big_q, k) - round_div(big_s * big_s, SCALE * k * k)
    if var < 0:
        raise RuntimeError(f"fixed-point variance rounded negative ({var})")
    return mu, var


def cleartext(xs: list[int], z: float, *, zero_shortcut: bool, heron_iters: int) -> dict[str, int]:
    """Same arithmetic as the all-to-all share protocol, with the secrets in the clear."""
    mu, var = fixed_moments(xs)
    if zero_shortcut and var == 0:
        sigma = 0
    else:
        guess = G0 * SCALE
        for _ in range(heron_iters):
            if guess == 0:
                raise RuntimeError("Heron divisor hit 0")
            guess = round_div(guess + round_div(var * SCALE, guess), 2)
        sigma = guess
    z_int = encode(z)
    y = mu + round_div(sigma * z_int, SCALE)
    return {"y": y, "mu": mu, "sigma": sigma, "var": var}


def real_reference(xs: list[int], z: float) -> dict[str, float]:
    """μ + zσ on the encoded reals, population divisor K. This is equation 21."""
    decoded = [x / SCALE for x in xs]
    mu = sum(decoded) / len(decoded)
    var = sum((value - mu) ** 2 for value in decoded) / len(decoded)
    sigma = math.sqrt(var) if var > 0.0 else 0.0
    return {"mu": mu, "sigma": sigma, "var": var, "y": mu + z * sigma}


def _decimal(value) -> Decimal:
    if isinstance(value, Decimal):
        return value
    if isinstance(value, Fraction):
        return Decimal(value.numerator) / Decimal(value.denominator)
    if isinstance(value, float):
        frac = Fraction(value)
        return Decimal(frac.numerator) / Decimal(frac.denominator)
    return Decimal(str(value))


def centralized(rows: list[list], z: np.ndarray) -> list[dict[str, float]]:
    """Equation 21 in ordinary arithmetic. No shares, no masks, no fixed point."""
    k = len(rows)
    width = len(rows[0])
    out = []
    with localcontext() as ctx:
        ctx.prec = 80
        for coord in range(width):
            xs = [_decimal(rows[client][coord]) for client in range(k)]
            mu = sum(xs, Decimal(0)) / k
            second = sum((value * value for value in xs), Decimal(0)) / k
            var = second - mu * mu
            if var < 0:
                var = Decimal(0)
            sigma = var.sqrt()
            y = mu + _decimal(float(z[coord])) * sigma
            out.append({"mu": float(mu), "sigma": float(sigma), "var": float(var), "y": float(y)})
    return out


def pairwise_masks(proto: Protocol, width: int) -> tuple[list[list[int]], list[list[int]]]:
    """SecAgg masks: for each pair, one side adds the PRG block and the other subtracts it."""
    masks_s = [[0] * width for _ in range(proto.k)]
    masks_q = [[0] * width for _ in range(proto.k)]
    for left in range(proto.k):
        for right in range(left + 1, proto.k):
            for coord in range(width):
                mask_s = proto.mask()
                mask_q = proto.mask()
                masks_s[left][coord] += mask_s
                masks_s[right][coord] -= mask_s
                masks_q[left][coord] += mask_q
                masks_q[right][coord] -= mask_q
    return masks_s, masks_q


def moments(proto: Protocol, xs: list[int]) -> tuple[list[int], list[int]]:
    """Shares of μ = S/K and V = Q/K − S²/K². The shares are not opened here."""
    k = proto.k
    mask_s, mask_q = pairwise_masks(proto, 1)
    shared_s = [xs[i] + mask_s[i][0] for i in range(k)]
    shared_q = [local_square(xs[i]) + mask_q[i][0] for i in range(k)]
    mu = proto.div_shared(shared_s, k)
    squared = proto.beaver(shared_s, shared_s)
    var = [
        a - b
        for a, b in zip(proto.div_shared(shared_q, k), proto.div_shared(squared, SCALE * k * k))
    ]
    # Auditor check. Clients do not open V; a negative value has no square root in the protocol.
    if sum(var) < 0:
        raise RuntimeError(f"fixed-point variance rounded negative ({sum(var)})")
    want_mu, want_var = fixed_moments(xs)
    if sum(mu) != want_mu or sum(var) != want_var:
        raise RuntimeError("moment shares do not sum to the fixed-point mean and variance")
    return mu, var


def sqrt_encode(var_units: int) -> int:
    """round(√(var_units / SCALE) · SCALE). The square root taken once V is in the clear."""
    if var_units == 0:
        return 0
    if var_units < 0:
        raise RuntimeError(f"variance is negative ({var_units})")
    rad = var_units * SCALE
    root = math.isqrt(rad)
    # Nearest integer. An integer radicand is never exactly halfway between two squares.
    if (root + 1) * (root + 1) - rad < rad - root * root:
        root += 1
    return root


def draw_from_opened(mu: int, var: int, z: float) -> dict[str, int]:
    """y = μ + zσ after one client has summed the shares. σ = 0 when V is 0."""
    sigma = sqrt_encode(var)
    y = mu + round_div(sigma * encode(z), SCALE)
    return {"y": y, "mu": mu, "sigma": sigma, "var": var}


def aggregator_index(k: int) -> int:
    """Client chosen from the seed hash. Uniform on 0 .. K-1, and the server never sees the seed."""
    if k < 1:
        raise RuntimeError("need at least one client")
    digest = hashlib.sha256(b"".join(sorted(client_seed(i) for i in range(k)))).digest()
    return int.from_bytes(digest, "little") % k


def draw_coordinate(proto: Protocol, xs: list[int], z: float, *, zero_shortcut: bool, heron_iters: int) -> dict[str, int | list[int]]:
    """One coordinate of the all-to-all protocol. Returns shares of y and the secrets they must sum to."""
    k = proto.k
    mu, var = moments(proto, xs)
    masked = proto.sealed_sum(proto.beaver(var, proto.split(proto.positive())), "var-mask")
    if (masked == 0) != (sum(var) == 0):
        raise RuntimeError("sealed zero test disagrees with the variance")
    if masked == 0 and zero_shortcut:
        return {"shares": list(mu), "mu": sum(mu), "sigma": 0, "var": 0}
    guess = proto.split(G0 * SCALE)
    for _ in range(heron_iters):
        quot = proto.div_secret(var, guess)
        guess = proto.div_shared([guess[i] + quot[i] for i in range(k)], 2)
    sigma = guess
    zsig = proto.div_shared([sigma[i] * encode(z) for i in range(k)], SCALE)
    shares = [mu[i] + zsig[i] for i in range(k)]
    return {"shares": shares, "mu": sum(mu), "sigma": sum(sigma), "var": sum(var)}


def exchange_seeds(proto: Protocol, dim: int) -> np.ndarray:
    """Clients exchange seeds on the sealed channel and hash them to one z per coordinate."""
    seeds = [client_seed(i) for i in range(proto.k)]
    inboxes = [[seeds[i]] for i in range(proto.k)]
    for src in range(proto.k):
        payload = seeds[src]
        for dst in range(proto.k):
            if src == dst:
                continue
            blob = _seal(proto.keys[dst], nonce_for(f"seed-{src}-{dst}", src, dst), payload)
            proto.server.relay(src, dst, "seed", blob)
            opened = _open(proto.keys[dst], blob)
            if opened != payload:
                raise RuntimeError("seed did not round-trip")
            inboxes[dst].append(opened)
    draws = []
    for inbox in inboxes:
        draws.append(truncated_z(joint_uniforms(sorted(inbox), dim), TAIL))
    if any(not np.array_equal(draws[0], other) for other in draws[1:]):
        raise RuntimeError("clients derived different z")
    return draws[0]


def aggregate(rows: list[list], server: Server, *, z: np.ndarray | None = None, zero_shortcut: bool = True, heron_iters: int = HERON_ITERS, rng_seed: int = 20261103) -> dict:
    """All-to-all Heron protocol. ``rows[client][coord]`` are the client values."""
    k = len(rows)
    if k < 1:
        raise RuntimeError("need at least one client")
    width = len(rows[0])
    if any(len(row) != width for row in rows):
        raise RuntimeError("clients do not have the same number of coordinates")
    encoded = [[encode(value) for value in row] for row in rows]
    proto = Protocol(k, server, random.Random(rng_seed))
    if z is None:
        z = exchange_seeds(proto, width)
    if len(z) != width:
        raise RuntimeError("z width does not match the coordinates")
    shares = [[] for _ in range(k)]
    mu, sigma, var = [], [], []
    for coord in range(width):
        column = [encoded[client][coord] for client in range(k)]
        drawn = draw_coordinate(
            proto,
            column,
            float(z[coord]),
            zero_shortcut=zero_shortcut,
            heron_iters=heron_iters,
        )
        for client in range(k):
            shares[client].append(drawn["shares"][client])
        mu.append(drawn["mu"])
        sigma.append(drawn["sigma"])
        var.append(drawn["var"])
        reference = cleartext(column, float(z[coord]), zero_shortcut=zero_shortcut, heron_iters=heron_iters)
        if (drawn["mu"], drawn["sigma"], drawn["var"], sum(drawn["shares"])) != (
            reference["mu"],
            reference["sigma"],
            reference["var"],
            reference["y"],
        ):
            raise RuntimeError(f"coordinate {coord} shares do not match the cleartext draw")
    for share in shares:
        server.deliver_plaintext("y", share)
    if server.sum_y() != [sum(share[c] for share in shares) for c in range(width)]:
        raise RuntimeError("server sum does not match the client shares")
    return {
        "encoded": encoded,
        "z": np.array([float(value) for value in z], dtype=np.float64),
        "mu": mu,
        "sigma": sigma,
        "var": var,
        "y": server.sum_y(),
        "shares": shares,
    }


def aggregate_client(rows: list[list], server: Server, *, z: np.ndarray | None = None, rng_seed: int = 20261103) -> dict:
    """Section 6.4. One client sums [S]_i and [Q]_i, computes y = μ + zσ, and forwards that vector."""
    k = len(rows)
    if k < 1:
        raise RuntimeError("need at least one client")
    width = len(rows[0])
    if any(len(row) != width for row in rows):
        raise RuntimeError("clients do not have the same number of coordinates")
    encoded = [[encode(value) for value in row] for row in rows]
    proto = Protocol(k, server, random.Random(rng_seed))
    # Seeds pick the aggregator and the draw. An explicit z forces the same
    # draw as the all-to-all run.
    derived = exchange_seeds(proto, width)
    if z is None:
        z = derived
    if len(z) != width:
        raise RuntimeError("z width does not match the coordinates")
    aggregator = aggregator_index(k)
    mask_s, mask_q = pairwise_masks(proto, width)
    shares_s = []
    shares_q = []
    for client in range(k):
        shares_s.append([encoded[client][coord] + mask_s[client][coord] for coord in range(width)])
        shares_q.append([local_square(encoded[client][coord]) + mask_q[client][coord] for coord in range(width)])
        if k > 1 and client != aggregator and shares_s[client] == encoded[client]:
            raise RuntimeError("a weight share was sent without a mask")
    opened_s = [0] * width
    opened_q = [0] * width
    for client in range(k):
        if client == aggregator:
            got_s = shares_s[client]
            got_q = shares_q[client]
        else:
            got_s = proto.deliver_to(client, aggregator, "sum", shares_s[client])
            got_q = proto.deliver_to(client, aggregator, "square", shares_q[client])
        for coord in range(width):
            opened_s[coord] += got_s[coord]
            opened_q[coord] += got_q[coord]
    mu, sigma, var, y = [], [], [], []
    for coord in range(width):
        column = [encoded[client][coord] for client in range(k)]
        if opened_s[coord] != sum(column):
            raise RuntimeError(f"coordinate {coord}: weight masks did not cancel")
        if opened_q[coord] != sum(local_square(value) for value in column):
            raise RuntimeError(f"coordinate {coord}: square masks did not cancel")
        want_mu, want_var = fixed_moments(column)
        share_mu = round_div(opened_s[coord], k)
        share_var = round_div(opened_q[coord], k) - round_div(opened_s[coord] * opened_s[coord], SCALE * k * k)
        if (share_mu, share_var) != (want_mu, want_var):
            raise RuntimeError(f"coordinate {coord}: opened sums are not μ and V")
        drawn = draw_from_opened(share_mu, share_var, float(z[coord]))
        mu.append(drawn["mu"])
        sigma.append(drawn["sigma"])
        var.append(drawn["var"])
        y.append(drawn["y"])
    server.deliver_plaintext("y", y, src=aggregator)
    if server.opened_names != ["y"] or server.y_from != [aggregator] or server.sum_y() != y:
        raise RuntimeError("server did not receive one y from the aggregator")
    return {
        "encoded": encoded,
        "z": np.array([float(value) for value in z], dtype=np.float64),
        "mu": mu,
        "sigma": sigma,
        "var": var,
        "y": y,
        "aggregator": aggregator,
    }


def _fmt(values) -> str:
    return "[" + ", ".join(f"{float(v): .10f}" for v in values) + "]"


def _real_rows(encoded: list[list[int]], z: np.ndarray) -> list[dict[str, float]]:
    width = len(encoded[0])
    return [real_reference([encoded[c][i] for c in range(len(encoded))], float(z[i])) for i in range(width)]


def _within(got: float, want: float) -> bool:
    scale = max(1.0, abs(want))
    return abs(got - want) <= 1e-9 * scale


def _draw_error(name: str, y_units: list[int], var_units: list[int], mu_units: list[int], refs: list[dict[str, float]]) -> tuple[float, list[str]]:
    """Absolute gap between an opened y and equation 21. Sub-ulp variance opens the mean."""
    notes = []
    errs = []
    for coord, ref in enumerate(refs):
        got = y_units[coord] / SCALE
        err = abs(got - ref["y"])
        errs.append(err)
        if var_units[coord] == 0 and ref["var"] > 0.0:
            notes.append(f"c{coord}: variance under 1/{SCALE:g}, draw is the mean")
            if y_units[coord] != mu_units[coord]:
                raise RuntimeError(f"{name}: underflow did not open the mean")
            if err > 1e-6:
                raise RuntimeError(f"{name}: underflow moved y by {err}")
        elif var_units[coord] == 0:
            if y_units[coord] != mu_units[coord]:
                raise RuntimeError(f"{name}: zero variance did not open μ")
        elif not _within(got, ref["y"]):
            raise RuntimeError(f"{name}: y={got} centralized={ref['y']}")
    return (max(errs) if errs else 0.0), notes


def _open_sealed(key: bytes, blob: bytes) -> list[int] | None:
    try:
        return unpack_ints(_open(key, blob))
    except Exception:
        return None


def check_client_channel(server: Server, aggregator: int, k: int) -> None:
    """Masked sums and squares are sealed to the chosen client. The server receives one y."""
    if server.opened_names != ["y"] or server.y_from != [aggregator]:
        raise RuntimeError("server plaintext is not one y from the aggregator")
    if any(message.label.split("-", 1)[0] in ("sum", "square") and message.dst != aggregator for message in server.relayed):
        raise RuntimeError("a masked vector was sent to someone other than the aggregator")
    moment = [message for message in server.relayed if message.label.split("-", 1)[0] in ("sum", "square")]
    if k == 1:
        if moment:
            raise RuntimeError("the only client sent a masked vector to itself")
        return
    if len(moment) != 2 * (k - 1):
        raise RuntimeError("each other client sends its masked weights and its masked squares")
    senders = sorted(message.src for message in moment if message.label.startswith("sum"))
    if senders != [client for client in range(k) if client != aggregator]:
        raise RuntimeError("the weight shares do not come from every non-aggregator")
    for message in moment:
        plain = _open_sealed(client_key(aggregator), message.blob)
        if plain is None:
            raise RuntimeError("the aggregator could not open a moment share")
        for other in range(k):
            if other == aggregator:
                continue
            if _open_sealed(client_key(other), message.blob) == plain:
                raise RuntimeError("a non-aggregator opened a moment share")
        if _open_sealed(b"server-has-no-recipient-key", message.blob) == plain:
            raise RuntimeError("a key the server can hold opened a moment share")


@dataclass
class CaseResult:
    name: str
    k: int
    exact: bool
    value_ok: bool
    note: str
    abs_err: float
    client_err: float


def run_case(name: str, rows: list[list], z: np.ndarray, **kwargs) -> CaseResult:
    server = Server()
    result = aggregate(rows, server, z=z, **kwargs)
    if server.opened_names != ["y"] * len(rows):
        raise RuntimeError(f"{name}: server plaintext is not one y share per client")
    refs = centralized(rows, result["z"])
    abs_err, notes = _draw_error(f"{name} all-to-all", result["y"], result["var"], result["mu"], refs)
    # A missing share must not already be the draw.
    if len(rows) > 1:
        partial = [result["y"][c] - result["shares"][-1][c] for c in range(len(result["y"]))]
        if partial == result["y"]:
            raise RuntimeError(f"{name}: the draw does not depend on the last share")
    client_server = Server()
    client = aggregate_client(rows, client_server, z=result["z"], rng_seed=kwargs.get("rng_seed", 20261103))
    check_client_channel(client_server, client["aggregator"], len(rows))
    if not np.array_equal(client["z"], result["z"]):
        raise RuntimeError(f"{name}: the two variants used different z")
    client_err, client_notes = _draw_error(f"{name} aggregator", client["y"], client["var"], client["mu"], refs)
    if client["var"] != result["var"] or client["mu"] != result["mu"]:
        raise RuntimeError(f"{name}: the variants opened different fixed-point moments")
    for coord, (left, right) in enumerate(zip(result["y"], client["y"])):
        if not _within(left / SCALE, right / SCALE):
            raise RuntimeError(f"{name}: coordinate {coord} variants differ ({left / SCALE} vs {right / SCALE})")
    note = "; ".join(dict.fromkeys(notes + client_notes))
    return CaseResult(name, len(rows), True, True, note, abs_err, client_err)


def check_beaver_shapes() -> None:
    """Equation 22-23 is the two-party case. K = 5 needs the cross term on one share only."""
    rng = random.Random(0)
    k = 5
    xs = [rng.randrange(-MASK, MASK) for _ in range(k - 1)]
    xs.append(123456 - sum(xs))
    ys = [rng.randrange(-MASK, MASK) for _ in range(k - 1)]
    ys.append(-98765 - sum(ys))
    a = [rng.randrange(-MASK, MASK) for _ in range(k - 1)]
    a.append(11 - sum(a))
    b = [rng.randrange(-MASK, MASK) for _ in range(k - 1)]
    b.append(13 - sum(b))
    c = [0] * (k - 1) + [sum(a) * sum(b)]
    eps = sum(xs) - sum(a)
    delta = sum(ys) - sum(b)
    want = sum(xs) * sum(ys)
    if sum(product_shares(xs, ys, a, b, c, eps, delta, "once")) != want:
        raise RuntimeError("adding the Beaver cross term once did not return the product")
    if sum(product_shares(xs, ys, a, b, c, eps, delta, "none")) == want:
        raise RuntimeError("dropping the cross term accidentally returned the product")
    if sum(product_shares(xs, ys, a, b, c, eps, delta, "all")) == want:
        raise RuntimeError("adding the cross term on every share accidentally returned the product")
    # K = 2, party 0 holds equation 22 and party 1 holds equation 23.
    left, right = 7, -4
    other_l, other_r = 3, 5
    a2, b2 = [1, 2], [8, -3]
    c2 = [0, sum(a2) * sum(b2)]
    eps2 = (left + other_l) - sum(a2)
    delta2 = (right + other_r) - sum(b2)
    shares = product_shares([left, other_l], [right, other_r], a2, b2, c2, eps2, delta2, "once")
    party1 = c2[0] + a2[0] * delta2 + b2[0] * eps2 + eps2 * delta2
    party2 = c2[1] + a2[1] * delta2 + b2[1] * eps2
    if shares != [party1, party2]:
        raise RuntimeError("K=2 Beaver shares do not match the two-party formulas")
    if party1 + party2 != (left + other_l) * (right + other_r):
        raise RuntimeError("K=2 Beaver product is wrong")


def check_field_division() -> str:
    """A prime-field inverse implements division only when the denominator divides the numerator."""
    inverse = pow(4, -1, P)
    raw = (2 * inverse) % P
    if raw == encode("0.5") or raw == 1:
        raise RuntimeError("field inverse unexpectedly matched the real quotient 2/4")
    return (
        f"  field 2·4⁻¹ mod (2⁶¹-1) = {raw}   real quotient = 0.5\n"
        "  the quotient step has to be ordinary division of the integer shares"
    )


def check_heron_zero() -> str:
    """Finite Heron on an agreement input. The shortcut is what makes y equal μ."""
    rows = [["1"], ["1"], ["1"], ["1"], ["1"]]
    z = np.array([0.2])
    lines = []
    for steps in (8, HERON_ITERS, 80):
        result = aggregate(rows, Server(), z=z, zero_shortcut=False, heron_iters=steps, rng_seed=1)
        sigma = result["sigma"][0] / SCALE
        err = abs(result["y"][0] - result["mu"][0]) / SCALE
        lines.append(
            f"  Heron T={steps:<2}  σ={sigma:.3e} ({result['sigma'][0]} units)  |y-μ|={err:.3e}"
        )
        if result["sigma"][0] == 0:
            raise RuntimeError("bare Heron returned exact 0; the shortcut would be unnecessary")
    exact = aggregate(rows, Server(), z=z, zero_shortcut=True, heron_iters=HERON_ITERS, rng_seed=1)
    if exact["y"][0] != exact["mu"][0] or exact["sigma"][0] != 0:
        raise RuntimeError("zero-variance shortcut did not open μ")
    lines.append("  sealed V·r = 0  σ=0 (0 units)  |y-μ|=0")
    lines.append("  at 1 unit, |z|<1/2 makes z·σ round to 0 here; σ is still not 0")
    return "\n".join(lines)


def check_float_sum(shares: list[list[int]], total: list[int]) -> str:
    """float64 cannot add the masks back. The server has to sum the integers, then decode."""
    floated = [sum(float(share[c]) for share in shares) for c in range(len(total))]
    if all(abs(floated[c] - total[c]) <= 1.0 for c in range(len(total))):
        raise RuntimeError("float64 sum of the shares unexpectedly recovered y")
    worst = max(abs(floated[c] - total[c]) / SCALE for c in range(len(total)))
    return f"  decoding each share to float64 and adding misses y by {worst:.3e}"


def case_matrix(z_value: float) -> list[CaseResult]:
    z1 = np.array([z_value])
    z0 = np.array([0.0])
    edge = np.array([z_bound(TAIL)])
    third = [[Fraction(1, 3)], ["0"], ["0"], ["0"], ["0"]]
    specs = [
        ("1-sparse", [["0.03"], ["0"], ["0"], ["0"], ["0"]], z1),
        ("1-sparse negative", [["-0.03"], ["0"], ["0"], ["0"], ["0"]], z1),
        ("pm-C decoy", [["0.03"], ["100"], ["100"], ["-100"], ["-100"]], z1),
        ("agreement", [["1"], ["1"], ["1"], ["1"], ["1"]], z1),
        ("negative agreement", [["-2.5"], ["-2.5"], ["-2.5"], ["-2.5"], ["-2.5"]], edge),
        ("all zero", [["0"], ["0"], ["0"], ["0"], ["0"]], edge),
        ("close", [["0.50"], ["0.40"], ["0.60"], ["0.55"], ["0.45"]], z1),
        ("K=1", [["0.42"]], z1),
        ("K=2", [["0.03"], ["-0.07"]], z1),
        ("K=3", [["-4"], ["0.5"], ["1.25"]], z1),
        ("K=7 mixed", [["-1"], ["2"], ["0.5"], ["0.5"], ["-0.25"], ["4"], ["0"]], z1),
        ("one outlier", [["0"], ["0"], ["0"], ["0"], ["50"]], z1),
        ("cancelling", [["5"], ["-5"], ["5"], ["-5"]], z0),
        ("mixed signs", [["-0.2"], ["-0.1"], ["0"], ["0.4"], ["-0.3"]], z1),
        ("large", [["1e6"], ["-1e6"], ["1e6"], ["-1e6"], ["0"]], z1),
        ("huge", [["1e8"], ["-1e8"], ["1e8"], ["-1e8"], ["0"]], edge),
        ("small spread", [["1"], ["1"], ["1"], ["1"], ["1.0001"]], z1),
        ("sub-ulp spread", [["1"], ["1"], ["1"], ["1"], ["1.000000000001"]], z1),
        ("one third", third, z1),
        ("z = 0", [["0.03"], ["1"], ["-1"], ["0.5"], ["0.2"]], z0),
        ("z at +τ", [["0.03"], ["0"], ["0"], ["0"], ["0"]], edge),
        ("z at -τ", [["0.03"], ["0"], ["0"], ["0"], ["0"]], -edge),
    ]
    return [run_case(name, rows, z, rng_seed=1000 + index) for index, (name, rows, z) in enumerate(specs)]


def _report_demo(server: Server, result: dict) -> None:
    k = len(result["shares"])
    refs = _real_rows(result["encoded"], result["z"])
    labels: dict[str, int] = {}
    for message in server.relayed:
        kind = message.label.split("-", 1)[0]
        labels[kind] = labels.get(kind, 0) + 1
    central = centralized([list(row) for row in CLIENTS], result["z"])
    print("Gaussian aggregation, client-enforced shares")
    print(f"K={k}  D={len(COORD_NAMES)}  tail={TAIL}  τ={z_bound(TAIL):.6f}  fixed point 1/{SCALE}")
    print(f"All-to-all Heron  steps={HERON_ITERS}  public start g0={G0}")
    print("The server relays sealed client traffic and receives one share of y")
    print("from each client. It does not receive μ, σ, z, or a client update.")
    print()
    decoded = [value / SCALE for value in result["y"]]
    print("Opened to the server")
    print(f"  plaintext         : {len(server.y_shares)} shares of y, one from each client")
    print(f"  sum of shares     : {_fmt(decoded)}")
    print(f"  centralized μ+zσ  : {_fmt([ref['y'] for ref in central])}")
    print(f"  published μ+zσ    : {_fmt(PUBLISHED_Y)}")
    for coord, (got, published) in enumerate(zip(decoded, PUBLISHED_Y)):
        if abs(got - published) > 5e-10:
            raise RuntimeError(f"{COORD_NAMES[coord]} drifted from the published draw")
        if not _within(got, refs[coord]["y"]) or not _within(got, central[coord]["y"]):
            raise RuntimeError(f"{COORD_NAMES[coord]} does not match μ + zσ")
    print()
    print("Relay traffic with no plaintext vector")
    print(f"  sealed messages   : {len(server.relayed)}")
    for kind in ("seed", "eps", "delta", "den", "var", "residue"):
        print(f"  {kind:<14}  {labels.get(kind, 0)}")
    sample = next(message for message in server.relayed if message.label == "seed")
    bogus = _open(b"server-has-no-recipient-key", sample.blob)
    if bogus == client_seed(sample.src):
        raise RuntimeError("a key the server can hold decrypted a seed")
    print(
        f"  example           : client {sample.src} -> client {sample.dst}  "
        f"seed  {len(sample.blob)} bytes  hex={sample.blob[:12].hex()}"
    )
    share0 = result["shares"][0]
    print(f"  client 0's y share: {_fmt([value / SCALE for value in share0])}")
    if any(abs(share0[c] - result["y"][c]) <= 1 for c in range(len(share0))):
        raise RuntimeError("one client's share already equals y")
    print("  pairwise masks are derived from local seeds and are not relayed")
    print()
    print(check_float_sum(result["shares"], result["y"]))
    print()
    print("Auditor, not delivered")
    print("  columns           : " + ", ".join(COORD_NAMES))
    for client, row in enumerate(result["encoded"]):
        print(f"  client {client}          : {_fmt([value / SCALE for value in row])}")
    print(f"  μ                 : {_fmt([ref['mu'] for ref in refs])}")
    print(f"  σ                 : {_fmt([ref['sigma'] for ref in refs])}")
    print(f"  z                 : {_fmt(result['z'])}")
    print(f"  μ + zσ            : {_fmt([ref['y'] for ref in refs])}")
    print()
    print("Per coordinate")
    for coord, name in enumerate(COORD_NAMES):
        ref = refs[coord]
        got = result["y"][coord] / SCALE
        print(
            f"  {name:<12}  y={got: .10f}  μ={ref['mu']: .10f}  "
            f"σ={ref['sigma']: .10f}  z={float(result['z'][coord]): .6f}  "
            f"|dy|={abs(got - ref['y']):.3e}"
        )
    if abs(refs[0]["sigma"] - 0.012) > 1e-12:
        raise RuntimeError("1-sparse σ should be 0.4·|v| = 0.012")
    if result["sigma"][2] != 0 or result["y"][2] != result["mu"][2]:
        raise RuntimeError("agreement coordinate should open μ")
    if any(abs(float(result["z"][c])) > z_bound(TAIL) + 1e-12 for c in range(len(COORD_NAMES))):
        raise RuntimeError("z left the trimmed interval")


def _report_client(server: Server, client: dict, all_to_all: dict, all_messages: int) -> None:
    """The chosen client forwarded one y. It has to match the all-to-all opening and equation 21."""
    k = len(client["encoded"])
    check_client_channel(server, client["aggregator"], k)
    if not np.array_equal(client["z"], all_to_all["z"]):
        raise RuntimeError("the client aggregator derived a different z from the same seeds")
    if client["mu"] != all_to_all["mu"] or client["var"] != all_to_all["var"]:
        raise RuntimeError("the client aggregator opened different fixed-point moments")
    central = centralized([list(row) for row in CLIENTS], client["z"])
    decoded = [value / SCALE for value in client["y"]]
    labels: dict[str, int] = {}
    for message in server.relayed:
        kind = message.label.split("-", 1)[0]
        labels[kind] = labels.get(kind, 0) + 1
    print()
    print("Client aggregator")
    print(f"  chosen client     : {client['aggregator']}")
    print("  plaintext         : one y, forwarded by that client")
    print(f"  opened y          : {_fmt(decoded)}")
    print(f"  centralized μ+zσ  : {_fmt([ref['y'] for ref in central])}")
    print(f"  all-to-all y      : {_fmt([value / SCALE for value in all_to_all['y']])}")
    worst_central = 0.0
    worst_variant = 0.0
    for coord, name in enumerate(COORD_NAMES):
        got = decoded[coord]
        gap = abs(got - central[coord]["y"])
        between = abs(got - all_to_all["y"][coord] / SCALE)
        worst_central = max(worst_central, gap)
        worst_variant = max(worst_variant, between)
        if not _within(got, central[coord]["y"]):
            raise RuntimeError(f"{name}: aggregator y={got} centralized={central[coord]['y']}")
        if not _within(got, all_to_all["y"][coord] / SCALE):
            raise RuntimeError(f"{name}: aggregator and all-to-all disagree")
        print(
            f"  {name:<12}  y={got: .10f}  |dy|={gap:.3e}  "
            f"|y-all-to-all|={between:.3e}"
        )
    if client["sigma"][0] != encode("0.012") or client["y"][2] != client["mu"][2]:
        raise RuntimeError("aggregator missed the exact 1-sparse deviation or the agreement mean")
    print(f"  max |y-(μ+zσ)|  : {worst_central:.3e}")
    print(f"  max |variants|  : {worst_variant:.3e}")
    print(f"  sealed messages : {len(server.relayed)}   all-to-all {all_messages}")
    for kind in ("seed", "eps", "delta", "den", "var", "residue", "sum", "square"):
        print(f"  {kind:<14}  {labels.get(kind, 0)}")
    if labels.get("eps") or labels.get("delta") or labels.get("residue"):
        raise RuntimeError("the sum-and-square aggregator still ran an all-to-all opening")
    if len(server.relayed) >= all_messages:
        raise RuntimeError("the client aggregator did not send fewer sealed messages")


# One Beaver opening of S², then two openings in each Heron step. This is the
# paper's count of full-model exchanges, not the simulator's per-coordinate traffic.
ALL_TO_ALL_ROUNDS = 1 + 2 * HERON_ITERS


def model_communication(k: int) -> dict[str, int]:
    """Model vectors moved in one aggregation. One vector is one SecAgg upload.

    Short seeds are not included. SecAgg, the all-to-all protocol, and the
    client aggregator all use a pairwise seed setup of that same size.
    """
    if k < 1:
        raise RuntimeError("need at least one client")
    peer = ALL_TO_ALL_ROUNDS * (k - 1)
    return {
        "secagg_sent": 1,
        "secagg_recv": 0,
        "all_sent": peer + 1,
        "all_recv": peer,
        "cheap_other_sent": 0 if k == 1 else 2,
        "cheap_other_recv": 0,
        "cheap_agg_sent": 1,
        "cheap_agg_recv": 2 * (k - 1),
        "secagg_system": k,
        "all_system": k * (peer + 1),
        "cheap_system": 2 * (k - 1) + 1,
    }


def check_observed_models(server: Server, aggregator: int, k: int) -> None:
    """The relay log has to match the per-client model-vector count."""
    sent = [0] * k
    received = [0] * k
    for message in server.relayed:
        kind = message.label.split("-", 1)[0]
        if kind not in ("sum", "square"):
            continue
        sent[message.src] += 1
        received[message.dst] += 1
    sent[aggregator] += 1
    cost = model_communication(k)
    for client in range(k):
        if client == aggregator:
            if sent[client] != cost["cheap_agg_sent"] or received[client] != cost["cheap_agg_recv"]:
                raise RuntimeError("aggregator model traffic does not match the protocol count")
        elif sent[client] != cost["cheap_other_sent"] or received[client] != cost["cheap_other_recv"]:
            raise RuntimeError("non-aggregator model traffic does not match the protocol count")


def print_communication(k: int) -> None:
    """Per-client model vectors against one standard SecAgg upload."""
    cost = model_communication(k)
    sec_sent = cost["secagg_sent"]

    def line(name: str, sent: int, received: int) -> None:
        total = sent + received
        print(
            f"  {name:<22} {sent:>7}  {received:>7}  {total:>7}   "
            f"{sent / sec_sent:>6.1f}×  {total / sec_sent:>6.1f}×"
        )

    print()
    print(f"Communication per client, K={k}")
    print("One unit is one model vector, the size of one standard SecAgg upload.")
    print(f"All-to-all uses {ALL_TO_ALL_ROUNDS} full-model rounds between clients, then one share of y to the server.")
    print("The client aggregator sends masked weights and masked squares to one client, who forwards y.")
    print("Short seed exchanges are the same order as SecAgg's pairwise mask setup and are not in this table.")
    print(f"  {'role':<22} {'sent':>7}  {'recv':>7}  {'total':>7}   sent vs SecAgg   total vs SecAgg")
    line("SecAgg", cost["secagg_sent"], cost["secagg_recv"])
    line("all-to-all", cost["all_sent"], cost["all_recv"])
    if k > 1:
        line("cheap, other client", cost["cheap_other_sent"], cost["cheap_other_recv"])
    line("cheap, chosen client", cost["cheap_agg_sent"], cost["cheap_agg_recv"])
    print(
        f"  system, all clients    "
        f"SecAgg {cost['secagg_system']}   "
        f"all-to-all {cost['all_system']} ({cost['all_system'] / cost['secagg_system']:.1f}×)   "
        f"aggregator {cost['cheap_system']} ({cost['cheap_system'] / cost['secagg_system']:.1f}×)"
    )


def main() -> None:
    check_beaver_shapes()
    field_line = check_field_division()
    heron_lines = check_heron_zero()

    sparse_mu, sparse_var = fixed_moments([encode(value) for value in ("0.03", "0", "0", "0", "0")])
    if sparse_mu != encode("0.006") or sqrt_encode(sparse_var) != encode("0.012"):
        raise RuntimeError("1-sparse fixed-point moments are not μ=0.006 and σ=0.012")

    server = Server()
    demo = aggregate([list(row) for row in CLIENTS], server, rng_seed=20261103)
    _report_demo(server, demo)
    client_server = Server()
    client_demo = aggregate_client([list(row) for row in CLIENTS], client_server, rng_seed=20261103)
    _report_client(client_server, client_demo, demo, len(server.relayed))
    check_observed_models(client_server, client_demo["aggregator"], len(CLIENTS))
    print_communication(len(CLIENTS))

    # One z for the whole matrix, inside the legal band and away from 0.
    z_value = float(truncated_z(np.array([0.3]), TAIL)[0])
    results = case_matrix(z_value)
    print()
    print(f"Case matrix  z={z_value:.6f}  both variants against centralized μ + zσ")
    print(f"  {'case':<22} {'K':>2}  {'all-to-all':>12}  {'aggregator':>12}  note")
    for item in results:
        note = item.note or "matches μ + zσ"
        print(f"  {item.name:<22} {item.k:>2}  {item.abs_err:>12.3e}  {item.client_err:>12.3e}  {note}")
    if not all(item.exact and item.value_ok for item in results):
        raise RuntimeError("a case failed")

    print()
    print("Where a literal reading does not return the draw")
    print("  Beaver cross term on one share only (K=2 formulas, and K=5)")
    print("  adding it on every share, or on none, does not return S²")
    print(field_line)
    print("  agreement, bare Heron from g0=1, fixed point 1/SCALE")
    print(heron_lines)
    print()
    print("check: all-to-all and the client aggregator both open the centralized μ + zσ")


if __name__ == "__main__":
    main()
