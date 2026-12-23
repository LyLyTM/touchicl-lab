"""Exact toy models of tactile in-context learning components.

Inspired by the TouchICL abstract (arXiv:2612.37035): a training-free
framework with (1) Contact-Aware Context Construction (CCC), which
segments demonstrations around tactile transitions to cut token
overhead; (2) Adaptive Reasoning Granularity (ARG), which adapts
action granularity to contact state to cut VLM calls; and (3) reactive
high-frequency tactile monitoring that interrupts anomalies mid-chunk,
plus a self-evolving tactile skill library.

This lab does not reproduce TouchICL, its benchmarks (UniVTAC,
OpenViTac, TacMind), or any author numbers -- the abstract reports no
quantitative results. Every model below is defined explicitly here so
that all quantities are exact ``Fraction`` values computed by dynamic
programming or full census enumeration, standard library only.

Models
------
Trace compression (CCC). A true force trace of length ``T`` over
levels {0, 1, 2} is a Markov chain that stays at the same level with
probability ``stay`` (contact traces are piecewise constant). The
sensor observes each step correctly with probability ``1 - noise``,
else uniformly one of the other two levels. A context policy keeps a
subset of observed tokens; the trace is reconstructed by holding the
last kept value. Policies: ``full`` (keep everything), ``ccc`` (keep
the anchor plus every observed transition), ``median`` (median-of-3
filter, then keep its transitions), ``stride2`` (keep every second
step). Metrics: expected kept tokens and expected total absolute
reconstruction error against the *true* trace.

Budget-capped CCC. With no sensor noise and a hard cap of ``B`` kept
segment starts, compare keeping the first ``B`` segments, the ``B``
longest segments, the error-optimal ``B`` segments (census), and
uniform stride sampling with ``B`` tokens.

Attention dilution. ``k`` key tokens compete with ``m`` distractor
tokens of relative weight ``w`` each; the probability that attention
lands on a key token is ``k / (k + w*m)``.

Execution (ARG + reactive interruption). An episode of ``T`` steps;
at step ``t`` an anomaly starts with probability ``qs[t]``. The VLM
is called at chunk boundaries (a set of step indices). A local
monitor checks every step: it detects an active anomaly with
probability ``s`` per step and false-alarms with probability ``f``
per step when no anomaly is active. A detection or false alarm
interrupts the chunk, costs one extra VLM call, and recovery
succeeds with probability ``r`` (otherwise the episode fails). An
anomaly left undetected for more than ``L`` steps fails the episode;
an anomaly still active at a chunk boundary is noticed by the
replan and goes through the same recovery. Metrics: success
probability and expected VLM calls (counted until failure or the
end, so early failure truncates the count).

Skill library (self-evolving). There are ``M`` anomaly types, drawn
uniformly each episode. A type already in the library is recovered
with probability ``r_lib``; an unknown type is probed with success
probability ``r_probe``, and a successful probe adds the skill --
correctly with probability ``1 - eps``, poisoned with probability
``eps`` (a poisoned skill later recovers only with ``r_poison``).
A novelty variant makes each episode's type brand new (never
repeating) with probability ``nu``.
"""

from fractions import Fraction
from functools import lru_cache
from itertools import combinations, product

F = Fraction
LEVELS = (0, 1, 2)


# ---------------------------------------------------------------- CCC

def _obs_prob(true_level, obs_level, noise):
    return (1 - noise) if obs_level == true_level else noise / 2


def trace_policy(T, stay, noise, policy):
    """(expected tokens, expected reconstruction error) for a policy.

    Exact DP over (true level, previous observation, held value).
    ``median`` uses its own DP because the filtered value at step i
    depends on observations i-1, i, i+1 (one step of lookahead).
    """
    if policy == "median":
        return _trace_policy_median(T, stay, noise)
    if policy not in ("full", "ccc", "stride2"):
        raise ValueError(policy)
    dist = {}
    for tr in LEVELS:
        for ob in LEVELS:
            p = F(1, 3) * _obs_prob(tr, ob, noise)
            dist[(tr, ob, ob)] = dist.get((tr, ob, ob), F(0)) + p
    tokens = F(1)  # anchor token at step 0
    err = sum(p * abs(tr - held) for (tr, _ob, held), p in dist.items())
    for i in range(1, T):
        nd = {}
        for (tr, op, held), p in dist.items():
            for tr2 in LEVELS:
                pt = stay if tr2 == tr else (1 - stay) / 2
                for ob in LEVELS:
                    q = p * pt * _obs_prob(tr2, ob, noise)
                    if not q:
                        continue
                    if policy == "full":
                        keep = True
                    elif policy == "ccc":
                        keep = ob != op
                    else:  # stride2
                        keep = i % 2 == 0
                    held2 = ob if keep else held
                    if keep:
                        tokens += q
                    err += q * abs(tr2 - held2)
                    key = (tr2, ob, held2)
                    nd[key] = nd.get(key, F(0)) + q
        dist = nd
    return tokens, err


def _median3(a, b, c):
    return sorted((a, b, c))[1]


def _trace_policy_median(T, stay, noise):
    """Median-of-3 filter, then keep transitions of the filtered trace.

    Filtered value f_i = median(obs_{i-1}, obs_i, obs_{i+1}) with
    f_0 = obs_0 and f_{T-1} = obs_{T-1}. Reconstruction is the
    filtered trace itself (keeping its transitions is lossless).
    DP state: (true_{i-1}, obs_{i-2}, obs_{i-1}, f_{i-2}); the error
    and token for step i-1 are settled when obs_i arrives.
    """
    state = {}
    for tr in LEVELS:
        for ob in LEVELS:
            p = F(1, 3) * _obs_prob(tr, ob, noise)
            state[(tr, ob, ob, ob)] = p
    tokens = F(1)
    err = sum(p * abs(tr - ob) for (tr, ob, _a, _b), p in state.items())
    for i in range(1, T):
        nd = {}
        for (tr_prev, ob_m2, ob_m1, f_prev), p in state.items():
            for tr in LEVELS:
                pt = stay if tr == tr_prev else (1 - stay) / 2
                for ob in LEVELS:
                    q = p * pt * _obs_prob(tr, ob, noise)
                    if not q:
                        continue
                    f = _median3(ob_m2, ob_m1, ob)  # f_{i-1}
                    if i - 1 >= 1:
                        err += q * abs(tr_prev - f)
                        if f != f_prev:
                            tokens += q
                        f_new = f
                    else:
                        f_new = f_prev
                    key = (tr, ob_m1, ob, f_new)
                    nd[key] = nd.get(key, F(0)) + q
        state = nd
    for (tr, _ob_m2, ob_m1, f_prev), p in state.items():
        err += p * abs(tr - ob_m1)  # f_{T-1} = obs_{T-1}
        if ob_m1 != f_prev:
            tokens += p
    return tokens, err


def runs_of(trace):
    """[(start, length, level)] segments of a trace."""
    segs, start = [], 0
    for i in range(1, len(trace) + 1):
        if i == len(trace) or trace[i] != trace[start]:
            segs.append((start, i - start, trace[start]))
            start = i
    return segs


def _err_keep(trace, keep_starts):
    ks = set(keep_starts)
    held, err = trace[0], 0
    for i, v in enumerate(trace):
        if i in ks:
            held = v
        err += abs(v - held)
    return err


def budget_census(T, stay, B):
    """Budget-capped CCC census over all traces, Markov-weighted.

    Returns dict with expected segment count (uncapped CCC tokens),
    P(segments <= B), and expected reconstruction error for keeping
    the first B segments, the B longest, the optimal B, and stride
    sampling with B tokens. No sensor noise.
    """
    tot = {"segments": F(0), "fits": F(0), "first": F(0),
           "longest": F(0), "optimal": F(0), "stride": F(0)}
    for x in product(LEVELS, repeat=T):
        p = F(1, 3)
        for i in range(1, T):
            p *= stay if x[i] == x[i - 1] else (1 - stay) / 2
        segs = runs_of(x)
        starts = [s for s, _ln, _lv in segs]
        tot["segments"] += p * len(segs)
        if len(segs) <= B:
            tot["fits"] += p
        tot["first"] += p * _err_keep(x, starts[:B])
        longest = [s for s, _ln, _lv in
                   sorted(segs, key=lambda z: (-z[1], z[0]))[:B]]
        if 0 not in longest:
            longest = sorted(longest[1:] + [0]) if B > 1 else [0]
        tot["longest"] += p * _err_keep(x, sorted(longest))
        best = min(_err_keep(x, [0] + list(c))
                   for r in range(B)
                   for c in combinations(starts[1:], r))
        tot["optimal"] += p * best
        stride = list(range(0, T, max(1, T // B)))[:B]
        tot["stride"] += p * _err_keep(x, stride)
    return tot


def attention_mass(k, m, w):
    """P(attention lands on a key token): k key vs m distractors."""
    return F(k) / (k + w * m)


# ------------------------------------------------- ARG + interruption

def boundaries_fixed(T, h):
    return frozenset(range(0, T, h))


def boundaries_phases(phases):
    """phases: [(length, chunk)] -> boundary step indices."""
    b, t = set(), 0
    for length, h in phases:
        b.update(range(t, t + length, h))
        t += length
    return frozenset(b)


def execution(qs, boundaries, s, f, r, L):
    """(success probability, expected VLM calls), exact DP.

    State (t, a): a = -1 no active anomaly, else age in steps of an
    undetected anomaly. See module docstring for the rules.
    """
    T = len(qs)

    @lru_cache(maxsize=None)
    def go(t, a):
        if t == T:
            return F(1), F(0)
        call = F(1) if t in boundaries else F(0)
        q = qs[t]
        if a == -1:
            ts = tc = F(0)
            # no anomaly, no false alarm
            p = (1 - q) * (1 - f)
            sc, cc = go(t + 1, -1)
            ts += p * sc
            tc += p * cc
            # no anomaly, false alarm: interrupt + recovery
            p = (1 - q) * f
            ts += p * r * sc
            tc += p * (1 + r * cc)
            # anomaly starts, monitor detects it the same step
            p = q * s
            ts += p * r * sc
            tc += p * (1 + r * cc)
            # anomaly starts undetected, age 1
            p = q * (1 - s)
            if L >= 1:
                sc2, cc2 = go(t + 1, 1)
                ts += p * sc2
                tc += p * cc2
            return ts, call + tc
        ts = tc = F(0)
        sc, cc = go(t + 1, -1)
        # monitor detects this step
        ts += s * r * sc
        tc += s * (1 + r * cc)
        p = 1 - s
        if (t + 1) in boundaries or t + 1 == T:
            # replan at the boundary notices the anomaly
            ts += p * r * sc
            tc += p * r * cc
        elif a + 1 <= L:
            sc2, cc2 = go(t + 1, a + 1)
            ts += p * sc2
            tc += p * cc2
        # else: undetected too long, episode fails
        return ts, call + tc

    return go(0, -1)


# ------------------------------------------------------- skill library

def library_average(M, N, r_lib, r_probe, r_poison, eps):
    """Mean per-episode recovery success over N episodes, exact DP
    over (good skills, poisoned skills) with uniform anomaly types."""
    @lru_cache(maxsize=None)
    def go(n, g, p):
        if n == 0:
            return F(0)
        tot = F(g, M) * (r_lib + go(n - 1, g, p))
        tot += F(p, M) * (r_poison + go(n - 1, g, p))
        u = F(M - g - p, M)
        tot += u * (r_probe * (1 - eps) * (1 + go(n - 1, g + 1, p))
                    + r_probe * eps * (1 + go(n - 1, g, p + 1))
                    + (1 - r_probe) * go(n - 1, g, p))
        return tot

    return go(N, 0, 0) / N


def library_novelty_average(M, N, nu, r_lib, r_probe):
    """Like library_average with eps=0, but each episode's anomaly
    type is brand new (never repeats, never learned) w.p. nu."""
    @lru_cache(maxsize=None)
    def go(n, g):
        if n == 0:
            return F(0)
        tot = (1 - nu) * F(g, M) * (r_lib + go(n - 1, g))
        tot += (1 - nu) * F(M - g, M) * (
            r_probe * (1 + go(n - 1, g + 1))
            + (1 - r_probe) * go(n - 1, g))
        tot += nu * (r_probe * (1 + go(n - 1, g))
                     + (1 - r_probe) * go(n - 1, g))
        return tot

    return go(N, 0) / N
