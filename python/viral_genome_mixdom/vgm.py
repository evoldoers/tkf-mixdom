"""Reference implementation of the viral-genome MixDom spec, for adversarial checking.

Everything here is written to mirror the LaTeX spec exactly, so that the
numerical checks in checks.py test the SPEC, not some other construction.

Conventions
-----------
Nucleotides are 0..3 in the order A, C, G, T.  Codons are 0..63 with
A = 16*c0 + 4*c1 + c2.  Sequences are 1-D int arrays of nucleotides.
"""
import numpy as np

NUC = "ACGT"
A2I = {c: i for i, c in enumerate(NUC)}
PURINE = {A2I['A'], A2I['G']}

# ---------------------------------------------------------------- genetic code
# NCBI standard code, base order T,C,A,G in the table string.
_TABLE = ("FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG")
_TCAG = "TCAG"


def _aa_of_codon(A):
    """Amino acid letter of codon index A (ACGT order); '*' for stop."""
    c = [(A >> 4) & 3, (A >> 2) & 3, A & 3]
    idx = 0
    for b in c:
        idx = idx * 4 + _TCAG.index(NUC[b])
    return _TABLE[idx]


AA = np.array([_aa_of_codon(A) for A in range(64)])
IS_STOP = np.array([a == '*' for a in AA])
SENSE = np.where(~IS_STOP)[0]
STOP = np.where(IS_STOP)[0]


def is_transition(a, b):
    """True if nucleotides a != b are a transition (purine<->purine, pyr<->pyr)."""
    return (a in PURINE) == (b in PURINE)


# ---------------------------------------------------------------- substitution
def hky85_exch(kappa_s):
    """4x4 symmetric exchangeability S for HKY85 (zero diagonal)."""
    S = np.zeros((4, 4))
    for a in range(4):
        for b in range(4):
            if a != b:
                S[a, b] = kappa_s if is_transition(a, b) else 1.0
    return S


CLS_SV, CLS_SS, CLS_NV, CLS_NS = 0, 1, 2, 3   # syn/nonsyn x transversion/transition


def gy94_classes():
    """(64,64) int array: -1 where the rate is structurally zero, else the class index.

    Modified GY94: all 64 codons, block-diagonal between the sense clique and the
    stop clique (no sense<->stop).  Within a block, single-nucleotide changes only;
    stop<->stop is counted synonymous (both codons terminate translation).
    """
    C = -np.ones((64, 64), dtype=int)
    for A in range(64):
        for B in range(64):
            if A == B:
                continue
            if IS_STOP[A] != IS_STOP[B]:
                continue                      # blocked: no sense <-> stop
            a = [(A >> 4) & 3, (A >> 2) & 3, A & 3]
            b = [(B >> 4) & 3, (B >> 2) & 3, B & 3]
            diff = [k for k in range(3) if a[k] != b[k]]
            if len(diff) != 1:
                continue                      # multi-nucleotide change
            k = diff[0]
            ts = is_transition(a[k], b[k])
            syn = (AA[A] == AA[B])            # '*' == '*' counts as synonymous
            C[A, B] = (CLS_SS if ts else CLS_SV) if syn else (CLS_NS if ts else CLS_NV)
    return C


GY_CLASS = gy94_classes()


def gy94_exch(sigma, kappa_s, omega, cls=None):
    """(64,64) symmetric exchangeability for the modified GY94."""
    cls = GY_CLASS if cls is None else cls
    val = np.array([sigma, sigma * kappa_s, sigma * omega, sigma * omega * kappa_s])
    S = np.zeros((64, 64))
    m = cls >= 0
    S[m] = val[cls[m]]
    return S


def rate_matrix(S, pi):
    """Reversible generator R = S diag(pi), diagonal set to minus the row sum."""
    R = S * pi[None, :]
    np.fill_diagonal(R, 0.0)
    np.fill_diagonal(R, -R.sum(1))
    return R


def expected_rate(R, pi):
    return float(-(pi * np.diag(R)).sum())


def eig_rev(R, pi):
    """Spectral decomposition of the symmetrised generator.  Returns (xi, V)
    with Shat = V diag(xi) V^T, Shat_ij = R_ij sqrt(pi_i/pi_j)."""
    sq = np.sqrt(pi)
    Shat = R * sq[:, None] / sq[None, :]
    Shat = 0.5 * (Shat + Shat.T)              # symmetric up to round-off
    xi, V = np.linalg.eigh(Shat)
    return xi, V


def trans_matrix_blocks(R, pi, blocks, t):
    """exp(Rt) for a BLOCK-DIAGONAL reversible generator: each block exponentiated
    on its own, so the structurally-zero cross-block entries are exactly zero."""
    P = np.zeros_like(R)
    for idx in blocks:
        sub = R[np.ix_(idx, idx)]
        p = pi[idx]
        P[np.ix_(idx, idx)] = trans_matrix(sub, p / p.sum(), t)
    return P


def trans_matrix(R, pi, t):
    """exp(R t) via the symmetrised spectral decomposition."""
    xi, V = eig_rev(R, pi)
    sq = np.sqrt(pi)
    M = (V * np.exp(xi * t)[None, :]) @ V.T
    return M / sq[:, None] * sq[None, :]


# ---------------------------------------------------------------- TKF factors
def _U(x):
    """(1 - exp(-x)) / x, stable at x = 0."""
    x = np.asarray(x, dtype=float)
    small = np.abs(x) < 1e-6
    out = np.where(small, 1.0 - x / 2 + x * x / 6 - x ** 3 / 24,
                   -np.expm1(-np.where(small, 1.0, x)) / np.where(small, 1.0, x))
    return out if out.shape else float(out)


def _A(x):
    """x / (exp(x) - 1), stable at 0 (Bernoulli generating function)."""
    x = float(x)
    if abs(x) < 1e-3:
        return 1 - x / 2 + x * x / 12 - x ** 4 / 720 + x ** 6 / 30240
    return x / np.expm1(x)


def _dA(x):
    """d/dx [ x/(exp(x)-1) ]."""
    x = float(x)
    if abs(x) < 1e-3:
        return -0.5 + x / 6 - x ** 3 / 180 + x ** 5 / 5040
    e = np.expm1(x)
    return (e - x * np.exp(x)) / (e * e)


def ell(x):
    """D log U at x, i.e. x U'(x)/U(x) = x/(e^x - 1) - 1."""
    return _A(x) - 1.0


def ell2(x):
    """D^2 log U at x = x * d/dx[ x/(e^x-1) ]."""
    return float(x) * _dA(x)


def tkf_factors(lam, mu, t):
    """(alpha, beta, gamma) and their complements, numerically stable for lam -> mu.

    beta  = kappa s U(w) / D2,   1-beta  = 1/D2
    1-gamma = U(w) / (D2 U(s)),  with s = mu t, w = (mu-lam) t, D2 = e^{-w} + s U(w).
    """
    s, w = mu * t, (mu - lam) * t
    kappa = lam / mu
    Uw, Us = _U(w), _U(s)
    D2 = np.exp(-w) + s * Uw
    alpha = np.exp(-s)
    one_m_alpha = s * Us
    beta = kappa * s * Uw / D2
    one_m_beta = 1.0 / D2
    one_m_gamma = Uw / (D2 * Us)
    # stable gamma (spec eq:factors): gamma = (sigma/s) e^{-w} K / (D2 U(s)),
    # K = U(sigma) - e^{-sigma} U(w).  Algebraically identical to 1 - one_m_gamma
    # but accurate to full relative precision as gamma -> 0.
    sig = lam * t
    K = _U(sig) - np.exp(-sig) * Uw
    gamma = (sig / s) * np.exp(-w) * K / (D2 * Us) if s > 0 else 0.0
    return dict(alpha=alpha, one_m_alpha=one_m_alpha, beta=beta, one_m_beta=one_m_beta,
                gamma=gamma, one_m_gamma=one_m_gamma, kappa=kappa, s=s, w=w, D2=D2,
                Uw=Uw, Us=Us)


# state order for the 5-state TKF pair HMMs
S_, M_, I_, D_, E_ = 0, 1, 2, 3, 4
SMIDE = [S_, M_, I_, D_, E_]


FACTORS = ('alpha', 'one_m_alpha', 'beta', 'one_m_beta', 'gamma', 'one_m_gamma',
           'kappa', 'one_m_kappa')


def tau_from_factors(f):
    """5x5 TKF91 joint pair-HMM matrix from the eight independent log-factors."""
    a, ma = f['alpha'], f['one_m_alpha']
    b, mb = f['beta'], f['one_m_beta']
    g, mg = f['gamma'], f['one_m_gamma']
    k, mk = f['kappa'], f['one_m_kappa']
    tau = np.zeros((5, 5))
    for i in (S_, M_, I_):
        tau[i, M_] = mb * a * k
        tau[i, I_] = b
        tau[i, D_] = mb * ma * k
        tau[i, E_] = mb * mk
    tau[D_, M_] = mg * a * k
    tau[D_, I_] = g
    tau[D_, D_] = mg * ma * k
    tau[D_, E_] = mg * mk
    return tau


# which factors appear (with what multiplicity) in each entry of tau
FACTOR_OF = {}
for _i in (S_, M_, I_):
    FACTOR_OF[(_i, M_)] = ('one_m_beta', 'alpha', 'kappa')
    FACTOR_OF[(_i, I_)] = ('beta',)
    FACTOR_OF[(_i, D_)] = ('one_m_beta', 'one_m_alpha', 'kappa')
    FACTOR_OF[(_i, E_)] = ('one_m_beta', 'one_m_kappa')
FACTOR_OF[(D_, M_)] = ('one_m_gamma', 'alpha', 'kappa')
FACTOR_OF[(D_, I_)] = ('gamma',)
FACTOR_OF[(D_, D_)] = ('one_m_gamma', 'one_m_alpha', 'kappa')
FACTOR_OF[(D_, E_)] = ('one_m_gamma', 'one_m_kappa')


def factor_counts(n):
    """n_{log xi} for a 5x5 link-level count matrix n."""
    out = {k: 0.0 for k in FACTORS}
    for (i, j), fs in FACTOR_OF.items():
        for f in fs:
            out[f] += n[i, j]
    return out


def tkf91_tau(lam, mu, t, mult=None):
    """5x5 TKF91 joint pair-HMM transition matrix over (S,M,I,D,E)."""
    ff = tkf_factors(lam, mu, t)
    f = {'alpha': ff['alpha'], 'one_m_alpha': ff['one_m_alpha'],
         'beta': ff['beta'], 'one_m_beta': ff['one_m_beta'],
         'gamma': ff['gamma'], 'one_m_gamma': ff['one_m_gamma'],
         'kappa': ff['kappa'], 'one_m_kappa': 1.0 - ff['kappa']}
    if mult:
        f = {k: v * mult.get(k, 1.0) for k, v in f.items()}
    return tau_from_factors(f)
def tkf92_tau(lam, mu, r, t, mult=None):
    """5x5 TKF92 joint pair-HMM transition matrix: fragment self-loops r."""
    tau = tkf91_tau(lam, mu, t, mult)
    tp = tau.copy()
    for X in (M_, I_, D_):
        tp[X, :] = (1 - r) * tau[X, :]
        tp[X, X] += r
    return tp


# ---------------------------------------------------------------- model object
class VGM:
    """The viral genome model: two domain types F (nucleotide) and G (codon)."""

    def __init__(self, kappa0, vF, lamF, muF, rF, piF, kappa_sF,
                 lamG, muG, rG, piG, sigmaG, kappa_sG, omegaG, t, sigmaF=1.0):
        self.kappa0, self.vF, self.vG = kappa0, vF, 1.0 - vF
        self.lam = {'F': lamF, 'G': lamG}
        self.mu = {'F': muF, 'G': muG}
        self.r = {'F': rF, 'G': rG}
        self.t = t
        self.piF, self.piG = piF, piG
        self.kappa_sF, self.sigmaF = kappa_sF, sigmaF
        self.sigmaG, self.kappa_sG, self.omegaG = sigmaG, kappa_sG, omegaG
        self.v = {'F': self.vF, 'G': self.vG}
        self._build()

    def _build(self):
        t = self.t
        self.SF = self.sigmaF * hky85_exch(self.kappa_sF)
        self.RF = rate_matrix(self.SF, self.piF)
        self.PF = trans_matrix(self.RF, self.piF, t)
        self.JF = self.piF[:, None] * self.PF           # joint match weights
        self.SG = gy94_exch(self.sigmaG, self.kappa_sG, self.omegaG)
        self.RG = rate_matrix(self.SG, self.piG)
        self.PG = trans_matrix_blocks(self.RG, self.piG, [SENSE, STOP], t)
        self.JG = self.piG[:, None] * self.PG
        if getattr(self, 'JF_mult', None) is not None:
            self.JF = self.JF * self.JF_mult
        if getattr(self, 'JG_mult', None) is not None:
            self.JG = self.JG * self.JG_mult
        mult = getattr(self, 'mult', {}) or {}
        self.tau = {d: tkf91_tau(self.lam[d], self.mu[d], t, mult.get(d)) for d in 'FG'}
        self.taup = {d: tkf92_tau(self.lam[d], self.mu[d], self.r[d], t, mult.get(d)) for d in 'FG'}
        self.z = {d: self.tau[d][S_, E_] for d in 'FG'}   # P(region of type d is empty in both)
        self.zbar = sum(self.v[d] * self.z[d] for d in 'FG')
        self.ren = 1.0 / (1.0 - self.kappa0 * self.zbar)  # renewal (null-path) factor
        self._codon_factors()

    # ---- codon emission chain-rule factors ------------------------------
    def _codon_factors(self):
        """m1/m2/m3 for matches and p1/p2/p3 for inserts & deletes."""
        J = self.JG.reshape(4, 4, 4, 4, 4, 4)           # a0 a1 a2 b0 b1 b2
        m1 = J.sum(axis=(1, 2, 4, 5))                   # (a0,b0)
        m12 = J.sum(axis=(2, 5))                        # (a0,a1,b0,b1)
        with np.errstate(divide='ignore', invalid='ignore'):
            self.m1 = m1
            self.m2 = np.where(m1[:, None, :, None] > 0,
                               m12.transpose(0, 1, 2, 3) / np.where(
                                   m1[:, None, :, None] > 0, m1[:, None, :, None], 1.0), 0.0)
            # m2 indexed [a0, a1, b0, b1]
            self.m3 = np.where(m12[:, :, :, :, None, None] > 0,
                               J.transpose(0, 1, 3, 4, 2, 5) / np.where(
                                   m12[:, :, :, :, None, None] > 0,
                                   m12[:, :, :, :, None, None], 1.0), 0.0)
            # m3 indexed [a0, a1, b0, b1, a2, b2]
        pi = self.piG.reshape(4, 4, 4)
        p1 = pi.sum(axis=(1, 2))
        p12 = pi.sum(axis=2)
        self.p1 = p1
        self.p2 = np.where(p1[:, None] > 0, p12 / np.where(p1[:, None] > 0, p1[:, None], 1.0), 0.0)
        self.p3 = np.where(p12[:, :, None] > 0, pi / np.where(p12[:, :, None] > 0, p12[:, :, None], 1.0), 0.0)

    # ---- region entry / exit --------------------------------------------
    def entry(self, d, Y):
        """S -> (d, Y) weight of the collapsed machine (includes the null-path factor)."""
        return self.kappa0 * self.v[d] * self.tau[d][S_, Y] * self.ren

    def end(self):
        return (1.0 - self.kappa0) * self.ren

    def exitw(self, d, X):
        return self.taup[d][X, E_]


# ---------------------------------------------------------------- the machine
# reduced state space: S, E, F_M, F_I, F_D, G_{X,p} for X in MID, p in 1,2,3
ST_S, ST_E = 0, 1
F_STATES = {M_: 2, I_: 3, D_: 4}
G_STATES = {(X, p): 5 + 3 * k + (p - 1) for k, X in enumerate((M_, I_, D_)) for p in (1, 2, 3)}
NSTATE = 14
ST_NAMES = ['S', 'E', 'F_M', 'F_I', 'F_D'] + \
           [f'G_{"MID"[k]}{p}' for k in range(3) for p in (1, 2, 3)]

# (di, dj) advance of each state
DELTA = np.zeros((NSTATE, 2), dtype=int)
DELTA[F_STATES[M_]] = (1, 1); DELTA[F_STATES[I_]] = (0, 1); DELTA[F_STATES[D_]] = (1, 0)
for (X, p), u in G_STATES.items():
    DELTA[u] = {M_: (1, 1), I_: (0, 1), D_: (1, 0)}[X]


def build_transitions(mdl):
    """List of (u, v, weight, tag).  tag records what the transition is made of,
    for the count resolution:
        ('intra', d, X, Y)  stay inside the current region
        ('phase',)          within-codon advance
        ('renew', d, X, d2, Y) leave region (d,X), enter a new region (d2,Y)
        ('start', d, Y)     S -> first visible region
        ('stop', d, X)      leave region (d,X) and finish
        ('startstop',)      S -> E
    """
    T = []
    for Y in (M_, I_, D_):
        T.append((ST_S, F_STATES[Y], mdl.entry('F', Y), ('start', 'F', Y)))
        T.append((ST_S, G_STATES[(Y, 1)], mdl.entry('G', Y), ('start', 'G', Y)))
    T.append((ST_S, ST_E, mdl.end(), ('startstop',)))

    def src(d, X):
        return F_STATES[X] if d == 'F' else G_STATES[(X, 3)]

    for d in 'FG':
        for X in (M_, I_, D_):
            u = src(d, X)
            ex = mdl.exitw(d, X)
            for Y in (M_, I_, D_):
                # same region
                T.append((u, src2(d, Y), mdl.taup[d][X, Y], ('intra', d, X, Y)))
                # new region
                for d2 in 'FG':
                    T.append((u, src2(d2, Y), ex * mdl.entry(d2, Y), ('renew', d, X, d2, Y)))
            T.append((u, ST_E, ex * mdl.end(), ('stop', d, X)))
    for X in (M_, I_, D_):
        T.append((G_STATES[(X, 1)], G_STATES[(X, 2)], 1.0, ('phase',)))
        T.append((G_STATES[(X, 2)], G_STATES[(X, 3)], 1.0, ('phase',)))
    return T


def src2(d, Y):
    """Destination state when ENTERING a region of type d in TKF92 state Y."""
    return F_STATES[Y] if d == 'F' else G_STATES[(Y, 1)]


def emission_tables(mdl, x, y):
    """E[state, i, j] = emission weight of `state` at cell (i,j) (0 if inaccessible)."""
    n, m = len(x), len(y)
    Em = np.zeros((NSTATE, n + 1, m + 1))
    Em[ST_S, 0, 0] = 1.0
    Em[ST_E] = 1.0                      # E emits nothing; only reached at (n,m)
    ii = np.arange(1, n + 1)
    jj = np.arange(1, m + 1)
    # ---- F region
    if n and m:
        Em[F_STATES[M_], 1:, 1:] = mdl.JF[np.ix_(x, y)]
    if m:
        Em[F_STATES[I_], :, 1:] = mdl.piF[y][None, :]
    if n:
        Em[F_STATES[D_], 1:, :] = mdl.piF[x][:, None]
    # ---- G region, match
    if n and m:
        Em[G_STATES[(M_, 1)], 1:, 1:] = mdl.m1[np.ix_(x, y)]
    if n > 1 and m > 1:
        for i in range(2, n + 1):
            for j in range(2, m + 1):
                Em[G_STATES[(M_, 2)], i, j] = mdl.m2[x[i - 2], x[i - 1], y[j - 2], y[j - 1]]
    if n > 2 and m > 2:
        for i in range(3, n + 1):
            for j in range(3, m + 1):
                Em[G_STATES[(M_, 3)], i, j] = mdl.m3[x[i - 3], x[i - 2], y[j - 3], y[j - 2],
                                                     x[i - 1], y[j - 1]]
    # ---- G region, insert (emits y only)
    if m:
        Em[G_STATES[(I_, 1)], :, 1:] = mdl.p1[y][None, :]
    for j in range(2, m + 1):
        Em[G_STATES[(I_, 2)], :, j] = mdl.p2[y[j - 2], y[j - 1]]
    for j in range(3, m + 1):
        Em[G_STATES[(I_, 3)], :, j] = mdl.p3[y[j - 3], y[j - 2], y[j - 1]]
    # ---- G region, delete (emits x only)
    if n:
        Em[G_STATES[(D_, 1)], 1:, :] = mdl.p1[x][:, None]
    for i in range(2, n + 1):
        Em[G_STATES[(D_, 2)], i, :] = mdl.p2[x[i - 2], x[i - 1]]
    for i in range(3, n + 1):
        Em[G_STATES[(D_, 3)], i, :] = mdl.p3[x[i - 3], x[i - 2], x[i - 1]]
    return Em


def forward_backward(mdl, x, y, mask=None, want_counts=True):
    """Dense (unbanded) forward-backward on the reduced machine.

    mask[state, i, j] in {0,1} multiplies the emission weight (annotations / band).
    Returns dict with Z, and if want_counts the transition posteriors by tag.
    """
    n, m = len(x), len(y)
    T = build_transitions(mdl)
    Em = emission_tables(mdl, x, y)
    if mask is not None:
        Em = Em * mask
    fwd = np.zeros((NSTATE, n + 1, m + 1))
    fwd[ST_S, 0, 0] = 1.0
    order = sorted(((i, j) for i in range(n + 1) for j in range(m + 1)), key=lambda c: (c[0] + c[1], c[0]))
    for (i, j) in order:
        for (u, v, wgt, tag) in T:
            fu = fwd[u, i, j]
            if fu == 0.0:
                continue
            di, dj = DELTA[v]
            i2, j2 = i + di, j + dj
            if i2 > n or j2 > m:
                continue
            e = Em[v, i2, j2]
            if e == 0.0:
                continue
            fwd[v, i2, j2] += fu * wgt * e
    Z = fwd[ST_E, n, m]
    out = {'Z': Z, 'fwd': fwd, 'Em': Em}
    if not want_counts or Z == 0.0:
        return out
    bwd = np.zeros((NSTATE, n + 1, m + 1))
    bwd[ST_E, n, m] = 1.0
    for (i, j) in reversed(order):
        for (u, v, wgt, tag) in T:
            di, dj = DELTA[v]
            i2, j2 = i + di, j + dj
            if i2 > n or j2 > m:
                continue
            e = Em[v, i2, j2]
            if e == 0.0:
                continue
            bwd[u, i, j] += wgt * e * bwd[v, i2, j2]
    counts = {}
    for (u, v, wgt, tag) in T:
        di, dj = DELTA[v]
        acc = 0.0
        for (i, j) in order:
            i2, j2 = i + di, j + dj
            if i2 > n or j2 > m:
                continue
            e = Em[v, i2, j2]
            if e == 0.0:
                continue
            acc += fwd[u, i, j] * wgt * e * bwd[v, i2, j2]
        if acc:
            counts[tag] = counts.get(tag, 0.0) + acc / Z
    # emission posteriors
    post = (fwd * bwd) / Z
    out.update(bwd=bwd, counts=counts, post=post)
    return out
