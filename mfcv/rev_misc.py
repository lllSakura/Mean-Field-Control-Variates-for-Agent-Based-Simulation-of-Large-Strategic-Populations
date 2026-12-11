"""Revision diagnostics: bias constant with exogenous inputs (ride-hailing), ride-hailing empty-zone and
over-matching frequencies, epidemic introduction/extinction, multi-start equilibrium checks, the epidemic
terminal-value convention, agent-level shadow reruns with recorded seeds, and the Sioux Falls instance with the
four destinations of largest inbound demand."""
import os, sys, json, time, copy
import numpy as np
from scipy import stats
from . import core as C, counts as CT, npzmodel as NM, analysis as AN, configs as CF, engine as E, pool as PL


# ---------------------------------------------------------------- bias constant with inputs (d > 0)
def bias_with_inputs(root, tag, fd=1e-4):
    """b = 1/2 sum_s tr(H_s Sigma_s) + 1/2 sum_t tr(Q_t Sigma^eta_t), Q_t = Hess_eta [Phi_t + V_{t+1} o f_t] at (m_t, etabar_t).
    Q_t = Hess_eta Phi_t + sum_x m_t(x) u_t(x) Hess_eta p_t(x) + Ecal_t H_{t+1} Ecal_t', Ecal_t = (diag(m_t) E_t)'(A_t - B_t)."""
    model, d, mod, m, P, _ = NM.load(os.path.join(root, 'data', tag + '.npz'), tag)
    T, n, pd = model.T, model.n, model.pdim
    lin = C.linearize(model, m); adj = C.adjoint(model, m, P, lin); S = C.innov_cov(model, m, P)
    t0 = time.time(); H = AN.hessians(model, m, P, lin, adj); t_h = time.time() - t0
    bnu = 0.5 * sum(np.trace(H[s] @ S[s]) for s in range(T + 1))
    beta = 0.0
    for t in range(T):
        eb = model.eta_mean(t); Se = model.eta_cov(t)
        u = adj['Ah'][t] - adj['Bh'][t]
        # second derivatives in eta by central differences of first derivatives
        def gp(e):
            g = np.zeros((n, pd)); gphi = np.zeros(pd)
            for j in range(pd):
                de = np.zeros(pd); de[j] = fd * max(1.0, abs(eb[j]))
                g[:, j] = (model.p(t, m[t], e + de) - model.p(t, m[t], e - de)) / (2 * de[j])
                gphi[j] = (model.phi(t, m[t], e + de) - model.phi(t, m[t], e - de)) / (2 * de[j])
            return g, gphi
        Hp = np.zeros((n, pd, pd)); Hphi = np.zeros((pd, pd))
        for j in range(pd):
            de = np.zeros(pd); de[j] = fd * max(1.0, abs(eb[j]))
            g1, f1 = gp(eb + de); g0, f0 = gp(eb - de)
            Hp[:, :, j] = (g1 - g0) / (2 * de[j]); Hphi[:, j] = (f1 - f0) / (2 * de[j])
        Hphi = 0.5 * (Hphi + Hphi.T)
        Dm = (model.A[t] - model.B[t]).toarray()
        Ecal = (lin['Dpe'][t] * m[t][:, None]).T @ Dm
        Q = Hphi + np.einsum('x,x,xij->ij', m[t], u, Hp) + Ecal @ H[t + 1] @ Ecal.T
        beta += 0.5 * np.trace(0.5 * (Q + Q.T) @ Se)
    return dict(tag=tag, b_state=float(bnu), b_input=float(beta), b=float(bnu + beta), t_hessian=t_h)


# ---------------------------------------------------------------- ride-hailing diagnostics
def ride_diag(root, Ns, R, seed=4242):
    tag = 'ride_t0'
    model, d, mod, m, P, _ = NM.load(os.path.join(root, 'data', tag + '.npz'), tag)
    ws = [CT.weight_set(d, d['hM'], d['kM'])]
    out = {}
    for N in Ns:
        F, MC, Q, Cc, EV, _ = CT.run(d, mod, N, R, seed + N, ws, store=True)
        idle = Cc[:, :-1, :9].astype(float)                    # R x T x 9
        D = np.rint(EV[:, :, :9] * N)                          # realised requests
        empty_any = float(np.mean((idle == 0).any(axis=(1, 2))))
        empty_frac = float(np.mean(idle == 0))
        with np.errstate(divide='ignore', invalid='ignore'):
            pz = np.where(idle > 0, 1 - np.exp(-(D / N) / (idle / N)), 0.0)
        pov = np.where(idle > 0, stats.binom.sf(D, idle, pz), 0.0)   # P(matched > requests | state, input)
        any_over = 1 - np.exp(np.log1p(-np.clip(pov, 0, 1 - 1e-15)).sum(axis=(1, 2)))
        exp_excess = float(np.mean(np.sum(np.where(idle > 0, idle * pz - np.minimum(idle * pz, D), 0.0), axis=(1, 2))))
        out[str(N)] = dict(R=R, P_any_empty_idle_zone=empty_any, frac_zone_periods_empty=empty_frac,
                           mean_P_overmatch_per_zone_period=float(pov.mean()), P_any_overmatch=float(any_over.mean()),
                           min_idle_share_flow=float(m[:-1, :9].min()))
        print('ride', N, out[str(N)], flush=True)
    return out


# ---------------------------------------------------------------- epidemic introduction/extinction
def sir_diag(root, Ns, R, seed=5151):
    tag = 'sir_t1'
    model, d, mod, m, P, _ = NM.load(os.path.join(root, 'data', tag + '.npz'), tag)
    ws = [CT.weight_set(d, d['hM'], d['kM'])]
    out = {}
    for N in Ns:
        F, MC, Q, Cc, EV, _ = CT.run(d, mod, N, R, seed + N, ws, store=True)
        I0 = Cc[:, 0, 3] + Cc[:, 0, 8]
        Rfin = (Cc[:, -1, 4] + Cc[:, -1, 9] + Cc[:, -1, 3] + Cc[:, -1, 8]) / N   # ever infected share at T
        M1 = MC[:, 0, :].sum(1)
        intro = I0 > 0
        major = Rfin > 0.1
        out[str(N)] = dict(R=R, P_no_initial_infection=float(np.mean(~intro)), theory_P_no_intro=float(0.99 ** N),
                           P_minor_given_intro=float(np.mean(~major[intro])) if intro.any() else None,
                           P_major=float(np.mean(major)), mean_attack_share=float(Rfin.mean()),
                           mean_F_no_intro=float(F[~intro].mean()) if (~intro).any() else None,
                           mean_F_intro=float(F[intro].mean()), VRF_M1=float(np.var(F - M1) / np.var(F)))
        print('sir', N, out[str(N)], flush=True)
    return out


# ---------------------------------------------------------------- multi-start equilibrium check
def multistart(name, theta, K=5, seed=0, iters=None):
    rng = np.random.default_rng(seed)
    flows = []; resid = []
    for k in range(K):
        model, solver = CF.build(name, theta)
        kind, opts = solver
        if kind == 'fp':
            if k == 0:
                hist = model.solve_mfe()
            else:
                # random initial routing policy -> its flow as the starting point
                pol = model.uniform_policy()
                for t in range(model.T):
                    for v in pol[t]:
                        if isinstance(pol[t], dict):
                            pol[t][v] = rng.dirichlet(np.ones(len(pol[t][v])))
                if isinstance(pol, list) and isinstance(pol[0], dict):
                    model.A = model.build_A(pol)
                else:
                    pol = rng.dirichlet(np.ones(pol.shape[-1]), size=pol.shape[:-1]); model.A = model.build_A(pol)
                m0, _ = C.forward(model)
                hist = model.solve_mfe(init=m0)
        else:
            o = dict(opts)
            if iters is not None:
                o['iters'] = iters
            pol0 = model.uniform_policy()
            if k > 0:
                mask = pol0 > 0
                r = rng.dirichlet(np.ones(pol0.shape[-1]), size=pol0.shape[:-1]) * mask
                pol0 = r / r.sum(-1, keepdims=True)
            model.uniform_policy = (lambda p=pol0: p.copy())
            hist = C.solve_policy_damped(model, **o)
        m, P = C.forward(model); flows.append(m); resid.append(float(hist[-1]))
    dev = [float(np.abs(f - flows[0]).max()) for f in flows]
    J = []
    return dict(name=name, theta=theta, K=K, max_flow_dev_from_first=dev, residuals=resid)


# ---------------------------------------------------------------- epidemic terminal-value convention
def sir_terminal_variant(theta=1.0):
    from . import sir as SI
    class SIRT(SI.SIR):
        def best_response(self, P):
            T, tmp = self.T, self.temp
            V = np.zeros((T + 1, 10)); pol = np.zeros((T, 2, SI.NA))
            priv = self.loss - self.theta * (1 - self.c)[None, :]
            for g in range(2):        # terminal day: day-T distancing loss and sickness cost are borne privately too
                V[T, g * 5:g * 5 + 3] = priv[g]; V[T, g * 5 + 3] = self.h[g]
            for t in range(T - 1, -1, -1):
                for g in range(2):
                    Vn = V[t + 1, g * 5:g * 5 + 3]; cm = Vn.min(); z = np.exp(-(Vn - cm) / tmp)
                    pol[t, g] = z / z.sum(); W = cm - tmp * np.log(z.sum())
                    VI = V[t + 1, g * 5 + 3]
                    for a in range(3):
                        p = P[t, g * 5 + a]
                        V[t, g * 5 + a] = priv[g, a] + p * VI + (1 - p) * W
                    V[t, g * 5 + 3] = self.h[g] + (1 - self.gamma) * V[t + 1, g * 5 + 3]
            return pol, V
    out = {}
    for lab, cls in [('base', SI.SIR), ('terminal', SIRT)]:
        mdl = cls(theta=theta, **CF.SIRPAR); C.solve_policy_damped(mdl, iters=600, a0=0.5, tol=1e-10)
        m, P = C.forward(mdl)
        J = sum(mdl.phi(t, m[t], np.zeros(1)) for t in range(mdl.T + 1))
        out[lab] = dict(J=float(J), last_day_contact_dist=m[-1][[0, 1, 2]].tolist())
    return out


# ---------------------------------------------------------------- agent-level shadow reruns
def agent_shadow(root, tag, Ns, Rs, outdir, seedbase):
    d = dict(np.load(os.path.join(root, 'data', tag + '.npz'))); mod = NM.module_for(tag)
    T, n, pdim = int(d['T']), int(d['n']), int(d['pdim'])
    args = [d[k] for k in ['m0cum', 'Aptr', 'Aidx', 'Acum', 'Bptr', 'Bidx', 'Bcum']]
    os.makedirs(outdir, exist_ok=True)
    for N, R in zip(Ns, Rs):
        path = os.path.join(outdir, f'{tag}_agent_N{N}.npz')
        if os.path.exists(path):
            continue
        seeds = [seedbase + 1000 * (N % 997) + c for c in range((R + 99) // 100)]
        outs = []
        t0 = time.perf_counter()
        for c, s in enumerate(seeds):
            r = min(100, R - 100 * c)
            res = E.simulate(N, r, s, T, n, pdim, *args, d['pref'], d['mref'], d['etabar'], d['W'], d['Weta'], d['cnaive'],
                             d['hM'], d['AhM'], d['BhM'], d['kM'], d['m0'], mod.envp, mod.phif, mod.draweta, d['par'], d['ipar'], False)
            outs.append(res[:6])
        F, Ft, Y, Pt, M, D = [np.concatenate([o[i] for o in outs]) for i in range(6)]
        np.savez_compressed(path, F=F, Y=Y, M=M, Dmax=D.max(1), Dmean=D.mean(1), seeds=np.array(seeds),
                            wall=np.array((time.perf_counter() - t0) / R))
        print(tag, N, 'agent done', flush=True)


# ---------------------------------------------------------------- Sioux Falls with the top-4 inbound destinations
def sioux_top4(outdir):
    model = CF.siouxfalls(dests=(10, 16, 22, 17))
    t0 = time.time(); hist = C.solve_policy_damped(model, iters=2000, a0=0.2); t_solve = time.time() - t0
    m, P = C.forward(model); T = model.T
    lin = C.linearize(model, m); adj = C.adjoint(model, m, P, lin)
    Wn = np.array([model.cnaive(t, m[t], model.eta_mean(min(t, T - 1))) for t in range(T + 1)])
    os.makedirs(outdir, exist_ok=True)
    PL.export_inputs(model, os.path.join(outdir, 'siouxtop_t0.npz'), pref=P, mref=m, adj=adj, Wlist=[adj['g'], Wn],
                     Weta=np.stack([adj['k'].reshape(T, 1), np.zeros((T, 1))]), cnaive=Wn)
    S = C.innov_cov(model, m, P)
    s2 = sum(adj['h'][s] @ S[s] @ adj['h'][s] for s in range(T + 1))
    J = sum(model.phi(t, m[t], np.zeros(1)) for t in range(T + 1))
    info = dict(n=model.n, n_od=len(model.ods), J=float(J), sigma2=float(s2), t_solve=t_solve, resid=float(hist[-1]))
    json.dump(info, open(os.path.join(outdir, 'siouxtop_info.json'), 'w'), indent=1)
    print('siouxtop', info, flush=True)
    return info
