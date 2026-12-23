"""One EM iteration for the viral genome model, exactly as the spec states it."""
import numpy as np
import fb
from vgm import (S_, M_, I_, D_, E_, F_STATES, G_STATES, VGM, hky85_exch,
                 gy94_exch, rate_matrix, GY_CLASS)
from resolve import resolve, bdi_stats
from mstep import (kappa_quadratic, bridge_UW, hky_mstep, gy_class_counts,
                   gy_mstep, pi_mstep_exact)
from check2 import emission_counts


def e_step(mdl, pairs):
    """Accumulate every sufficient statistic over the corpus.  Each pair carries
    its own time t_p; all t-dependent quantities are evaluated at that t_p."""
    acc = dict(logZ=0.0, gaps=0.0, Nreg={'F': 0.0, 'G': 0.0}, npairs=0.0,
               bdi={d: dict(B=0., D=0., S=0., L=0., M=0., T=0.) for d in 'FG'},
               F={'F': 0., 'G': 0.}, Efr={'F': 0., 'G': 0.},
               U={'F': np.zeros((4, 4)), 'G': np.zeros((64, 64))},
               W={'F': np.zeros(4), 'G': np.zeros(64)},
               V={'F': np.zeros(4), 'G': np.zeros(64)})
    for (x, y, tp) in pairs:
        if mdl.t != tp:
            mdl.t = tp; mdl._build()
        r = fb.run(mdl, x, y)
        if r['Z'] <= 0:
            raise RuntimeError("zero likelihood")
        acc['logZ'] += np.log(r['Z'])
        acc['npairs'] += 1
        R = resolve(mdl, r)
        ec = emission_counts(mdl, x, y, r)
        acc['gaps'] += R['gaps']
        for d in 'FG':
            acc['Nreg'][d] += R['Nreg'][d]
            acc['F'][d] += R['F'][d]
            acc['Efr'][d] += R['Efr'][d]
            st = bdi_stats(R['n'][d], mdl.lam[d], mdl.mu[d], tp, R['Nreg'][d])
            for k in acc['bdi'][d]:
                acc['bdi'][d][k] += st[k]
        for (d, eh, ei, ed, Rm, pi) in [('F', ec['eF'], ec['eFi'], ec['eFd'], mdl.RF, mdl.piF),
                                        ('G', ec['eG'], ec['eGi'], ec['eGd'], mdl.RG, mdl.piG)]:
            U, W = bridge_UW(Rm, pi, tp, eh)
            acc['U'][d] += U
            acc['W'][d] += W
            acc['V'][d] += eh.sum(1) + ei + ed
    return acc


def m_step(mdl, acc, fit=('indel', 'region', 'frag', 'subst'), pi_iters=100):
    Ntot = sum(acc['Nreg'].values())
    new = dict(kappa0=mdl.kappa0, vF=mdl.vF, lam=dict(mdl.lam), mu=dict(mdl.mu),
               r=dict(mdl.r))
    if 'region' in fit:
        new['kappa0'] = Ntot / (Ntot + acc['npairs'])
        new['vF'] = acc['Nreg']['F'] / Ntot
    if 'frag' in fit:
        for d in 'FG':
            new['r'][d] = acc['F'][d] / (acc['F'][d] + acc['Efr'][d])
    if 'indel' in fit:
        for d in 'FG':
            b = acc['bdi'][d]
            kap, lam, mu = kappa_quadratic(b['B'], b['D'], b['L'], b['M'], b['S'], b['T'])
            new['lam'][d], new['mu'][d] = lam, mu
    kf, sf, piF = mdl.kappa_sF, mdl.sigmaF, mdl.piF
    sg, kg, og, piG = mdl.sigmaG, mdl.kappa_sG, mdl.omegaG, mdl.piG
    if 'subst' in fit or 'pi' in fit:
        Vp = {d: acc['V'][d] + acc['U'][d].sum(0) for d in 'FG'}
        if 'subst' in fit:
            kf, sf = hky_mstep(acc['U']['F'], acc['W']['F'], mdl.piF)
            Uc, Nc = gy_class_counts(acc['U']['G'], acc['W']['G'], mdl.piG)
            sg, kg, og, _ = gy_mstep(Uc, Nc)
        if 'pi' in fit:
            piF = pi_mstep_exact(Vp['F'], acc['W']['F'], sf * hky85_exch(kf), mdl.piF, pi_iters)
            piG = pi_mstep_exact(Vp['G'], acc['W']['G'], gy94_exch(sg, kg, og), mdl.piG, pi_iters)
    return VGM(kappa0=new['kappa0'], vF=new['vF'],
               lamF=new['lam']['F'], muF=new['mu']['F'], rF=new['r']['F'],
               piF=piF, kappa_sF=kf, sigmaF=sf,
               lamG=new['lam']['G'], muG=new['mu']['G'], rG=new['r']['G'],
               piG=piG, sigmaG=sg, kappa_sG=kg, omegaG=og, t=mdl.t)
