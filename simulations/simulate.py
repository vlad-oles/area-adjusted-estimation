import numpy as np
import scipy
from scipy.optimize import root_scalar
import pandas as pd
import os
import json
import time
import sys
from mpi4py import MPI


_integration_diagnostic_reported = False


def sample(x, n, p, rng):
    x += rng.binomial(1, p)
    n += 1
    
    return x, n
    
def beta_cdf_cached(a, b):
    def cdf(u):
        if u <= 0:
            return 0.
        elif u >= 1:
            return 1.

        # regularized incomplete beta I_v(a,b)
        return scipy.special.betainc(a, b, u)
    
    return cdf

def beta_pdf_cached(a, b):
    # precompute normalization once
    norm = 1 / scipy.special.beta(a, b)
    am1, bm1 = a - 1, b - 1
    def pdf(v):
        return norm * (v**am1) * ((1-v)**bm1)

    return pdf

def Ndot1_cdf(u, as_, bs, Ns): # find Pr[Ndot1 < u] assuming p1 ~ Beta(a1, b1), p2 ~ Beta(a2, b2)
    global _integration_diagnostic_reported

    if u <= 0:
        return 0.
    elif u >= Ns[1] + Ns[2]:
        return 1.

    pdf_p1 = beta_pdf_cached(as_[1], bs[1])
    cdf_p2 = beta_cdf_cached(as_[2], bs[2])

    def calc_p2_thresh(u, p1):
        return (u - (1 - p1)*Ns[1]) / Ns[2]
    
    def integrand(p1):
        p1 = float(p1)
        p2_thresh = calc_p2_thresh(u, p1)

        return pdf_p1(p1) * cdf_p2(p2_thresh)
    
    # Integrate once over p1 in [0,1]. full_output preserves the calculation
    # while exposing QUADPACK's status instead of emitting an uninformative
    # warning without the simulation/posterior context.
    result = scipy.integrate.quad(integrand, 0, 1, full_output=1)
    cdf, error, info = result[:3]
    if (len(result) > 3 or not np.isfinite(cdf) or not np.isfinite(error)
            ) and not _integration_diagnostic_reported:
        _integration_diagnostic_reported = True
        a1, b1 = as_[1], bs[1]
        beta1 = scipy.special.beta(a1, b1)
        with np.errstate(all='ignore'):
            pdf_norm = np.inf if beta1 == 0 else 1/beta1
        probe_points = (a1/(a1 + b1), .5)
        probes = {}
        with np.errstate(all='ignore'):
            for p1 in probe_points:
                try:
                    probes[float(p1)] = float(integrand(p1))
                except Exception as exc:
                    probes[float(p1)] = f'{type(exc).__name__}: {exc}'
        diagnostic = {
            'rank': globals().get('rank'),
            'replication': globals().get('replication'),
            'q': globals().get('q'),
            'r': globals().get('r'),
            'ps': globals().get('ps'),
            'u': u,
            'as': as_,
            'bs': bs,
            'Ns': Ns,
            'n1': a1 + b1 - 1,
            'x1': a1 - .5,
            'n2': as_[2] + bs[2] - 1,
            'x2': as_[2] - .5,
            'p1_beta': beta1,
            'p1_betaln': scipy.special.betaln(a1, b1),
            'p1_pdf_norm_finite': bool(np.isfinite(pdf_norm)),
            'integrand_probes': probes,
            'quad_value': cdf,
            'quad_error': error,
            'quad_neval': info.get('neval'),
            'quad_subintervals': info.get('last'),
            'quad_message': result[3] if len(result) > 3 else None,
            'scipy_version': scipy.__version__,
        }
        print(f'INTEGRATION_DIAGNOSTIC {diagnostic!r}', file=sys.stderr, flush=True)
    return cdf

def Ndot1_quantile(q, as_, bs, Ns):
    # q in (0,1)
    def func(u):
        return float(Ndot1_cdf(u, as_, bs, Ns) - q)

    res = root_scalar(func, bracket=[0., Ns[1] + Ns[2]], method="brentq")
    return res.root

def sample_and_update(ps, Ns, eps, alpha, i, xs, ns, as_, bs, p_means, iter_data, rng):
    # Sample a new point and update the sampling ratio.
    xs[i], ns[i] = sample(xs[i], ns[i], ps[i], rng)
    try:
        sampling_ratio = ns[1]/ns[2]
    except ZeroDivisionError:
        sampling_ratio = float('nan')

    # Update the posterior from Jeffreys prior Beta(0.5, 0.5).
    as_[i] = xs[i] + .5
    bs[i] = ns[i] - xs[i] + .5
    
    # Update the estimates and relative error bound violation probability.
    p_means[i] = as_[i] / (as_[i] + bs[i]) # mean of Beta(a, b)
    try:
        Ndot1_hat = Ns[1]*(1 - xs[1]/ns[1]) + Ns[2]*xs[2]/ns[2] # MLE estimate
    except ZeroDivisionError:
        Ndot1_hat = violation_prob = float('nan')
    else:
        # Find equal-tailed (1-α)-credible interval for Ndot1.
        Ndot1_lower = Ndot1_quantile(alpha/2, as_, bs, Ns)
        Ndot1_upper = Ndot1_quantile(1 - alpha/2, as_, bs, Ns)
        # Find if it's contained in the target interval.
        is_violation = Ndot1_lower < Ndot1_hat / (1 + eps) or Ndot1_upper > Ndot1_hat / (1 - eps)
        violation_prob = int(is_violation)

    # Record sampling ratio, p1, p2, estimated area.
    iter_data.append([sampling_ratio, p_means[1], p_means[2], Ndot1_hat])
    
    return Ndot1_hat, violation_prob

def estimate_area(eps, alpha, ps, Ns, rng):
    # Initialize.
    xs = {1: 0, 2: 0}
    ns = {1: 0, 2: 0}
    # Jeffreys priors Beta(0.5, 0.5) for both p1 and p2.
    as_ = {1: .5, 2: .5}
    bs = {1: .5, 2: .5}
    p_means = {1: .5, 2: .5}
    iter_data = []

    # Sample 1 point from each class.
    for i in [1, 2]:
        Ndot1_hat, violation_prob = sample_and_update(ps, Ns, eps, alpha, i, xs, ns, as_, bs, p_means, iter_data, rng)

    # Sample until the probability of relative error bound violation is ≤ alpha.
    while violation_prob > alpha or np.isnan(violation_prob):
        # Use posterior distribution means for the target sampling ratio.
        target_ratio = Ns[1] / Ns[2] * (p_means[1] * (1 - p_means[1]) / p_means[2] / (1 - p_means[2]))**.5

        # Choose the class to sample from.
        i = 1 if ns[1] / ns[2] < target_ratio else 2

        # Sample from Class i and update the estimates.
        Ndot1_hat, violation_prob = sample_and_update(ps, Ns, eps, alpha, i, xs, ns, as_, bs, p_means, iter_data, rng)

    return Ndot1_hat, iter_data

def replication_rng(ps, Ns, replication):
    # A separate stream for each physical scenario and replication keeps
    # resumed runs independent of skipped files, grid order, and MPI size.
    parameters = np.asarray([ps[1], ps[2], Ns[1], Ns[2]], dtype=np.float64)
    seed = [replication, *(int(bits) for bits in parameters.view(np.uint64))]
    return np.random.default_rng(seed)


# =============================================== DO WORK
RATIO_COL = 'sampling_ratio'
P1_HAT_COL = 'p1_hat'
P2_HAT_COL = 'p2_hat'
AREA_COL = 'N_dot1'

root_dir = ''
params_path = os.path.join(root_dir, 'map_params.json')
params = json.load(open(params_path))

# Read map parameters.
eps = params['eps']
alpha = params['alpha']
configurations = [(
    {1: params['p1'], 2: params['p2']}, # misclassification rates
    {1: params['N1dot']*params['px_per_km2'], 2: params['N2dot']*params['px_per_km2']}, # mapped areas (pixels)
    None,
    None,
)]

grid_path = os.path.join(root_dir, 'map_params_grid.json')
if os.path.isfile(grid_path):
    grid = json.load(open(grid_path))
    N = round(sum(configurations[0][1].values()))
    # r = N1/N is mapped rare-class prevalence; q = p2*N2/N1.
    for r in grid['r']:
        if not 0 < r < 1:
            raise ValueError(f'r must be between 0 and 1, got {r}')
        N1 = round(r*N)
        N2 = N - N1
        if N1 == 0 or N2 == 0:
            raise ValueError(f'r={r} produces an empty mapped class')
        for q in grid['q']:
            p2 = q*N1/N2
            if not 0 <= p2 <= 1:
                raise ValueError(f'q={q}, r={r} produces invalid p2={p2}')
            configurations.append((
                {1: params['p1'], 2: p2},
                {1: N1, 2: N2},
                q,
                r,
            ))

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()

if rank == 0:
    print(f'{time.ctime()} {size=}')

n_simulations = 10000
for ps, Ns, q, r in configurations:
    # Ensure data dir exists.
    sim_dir = os.path.join(root_dir, f'eps={eps},alpha={alpha},p1={ps[1]:.4f},p2={ps[2]:.4f},N1={Ns[1]:.0f},N2={Ns[2]:.0f}')
    if q is not None:
        sim_dir += f',q={q!r},r={r!r}'
    # Reuse results saved before q and r were renamed. Keep a resumed
    # scenario in one directory so plotting can read its complete history.
    basenames = [os.path.basename(sim_dir)]
    if q is not None:
        stem = basenames[0].rsplit(',q=', 1)[0]
        basenames.append(f'{stem},q={r!r},r={q!r}')
    source_dirs = [
        os.path.join(directory, basename)
        for basename in basenames
        for directory in [os.path.join(root_dir, 'grid'), root_dir]
    ]
    if any(os.path.isfile(f'{directory}{suffix}')
           for directory in source_dirs for suffix in ('.tar.xz', '.tar.gz')):
        continue
    sim_dir = next((directory for directory in source_dirs if os.path.isdir(directory)), sim_dir)
    os.makedirs(sim_dir, exist_ok=True)

    for replication in range(n_simulations):
        if replication % size == rank:
            sim_path = os.path.join(sim_dir, f'replication_{replication}.csv')
            if os.path.isfile(sim_path):
                continue

            print(f'{time.ctime()} {rank=} starting {replication=}')
            rng = replication_rng(ps, Ns, replication)
            _, iter_data = estimate_area(eps, alpha, ps, Ns, rng)

            # Store experiment data.
            df = pd.DataFrame(
                data=iter_data,
                columns=[RATIO_COL, P1_HAT_COL, P2_HAT_COL, AREA_COL])
            # Only a fully written file counts as a completed replication.
            partial_path = f'{sim_path}.partial'
            df.to_csv(partial_path, index=False)
            os.replace(partial_path, sim_path)

            print(f'{time.ctime()} {rank=} finished {replication=}')

# Ensure every rank finishes writing before any rank enters MPI_Finalize.
sys.stdout.flush()
sys.stderr.flush()
comm.Barrier()

