#!/usr/bin/env python3
"""
Sequential stratified sampling for rare-class area estimation.

Implements Algorithm 1 from:
  "Accounting for needles amongst the earth observation haystacks:
   accurate area estimation of rare classes"

Usage:
    python estimate_area.py --N1 5000 --N2 95000 --delta 0.1 --alpha 0.05

Label one unit from each mapped class, then one unit at a time from the
selected class until the credible interval meets the precision target.
"""

import argparse
import sys
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
import scipy
import numpy as np


# ---------------------------------------------------------------------------
# Beta distribution functions
# ---------------------------------------------------------------------------

def beta_cdf_cached(a, b):
    def cdf(u):
        if u <= 0:
            return 0.
        elif u >= 1:
            return 1.

        # Regularized incomplete beta I_v(a,b).
        return scipy.special.betainc(a, b, u)
    
    return cdf


def beta_pdf_cached(a, b):
    # Precompute normalization once.
    norm = 1 / scipy.special.beta(a, b)
    am1, bm1 = a - 1, b - 1
    def pdf(v):
        return norm * (v**am1) * ((1-v)**bm1)

    return pdf


# ---------------------------------------------------------------------------
# N_{•1} distribution functions
# ---------------------------------------------------------------------------

def Ndot1_cdf(u, a1, b1, a2, b2, N1, N2):
    """
    Find Pr[Ndot1 < u] assuming p1 ~ Beta(a1, b1), p2 ~ Beta(a2, b2)
    """
    if u <= 0:
        return 0.
    elif u >= N1 + N2:
        return 1.

    pdf_p1 = beta_pdf_cached(a1, b1)
    cdf_p2 = beta_cdf_cached(a2, b2)

    def calc_p2_thresh(u, p1):
        return (u - (1 - p1)*N1) / N2
    
    def integrand(p1):
        p2_thresh = calc_p2_thresh(u, p1)

        return pdf_p1(p1) * cdf_p2(p2_thresh)
    
    # Integrate once over p1 in [0,1].
    cdf, _ = scipy.integrate.quad(integrand, 0, 1)
    
    return cdf


def Ndot1_quantile(q, a1, b1, a2, b2, N1, N2):
    """Compute the value of quantile q in (0,1) for N_{•1}."""
    def func(u):
        return Ndot1_cdf(u, a1, b1, a2, b2, N1, N2) - q

    res = scipy.optimize.root_scalar(func, bracket=[0., N1 + N2], method="brentq")
    return res.root

    
def credible_interval(x1, n1, x2, n2, N1, N2, alpha):
    """Return the equal-tail (1-alpha) credible interval for N_{•1}."""
    a1, b1 = x1 + .5, n1 - x1 + .5
    a2, b2 = x2 + .5, n2 - x2 + .5

    Ndot1_L = Ndot1_quantile(alpha/2, a1, b1, a2, b2, N1, N2)
    Ndot1_U = Ndot1_quantile(1 - alpha/2, a1, b1, a2, b2, N1, N2)

    return Ndot1_L, Ndot1_U


# ---------------------------------------------------------------------------
# Area estimate
# ---------------------------------------------------------------------------

def point_estimate(x1, n1, x2, n2, N1, N2):
    """MLE area-adjusted estimate: N̂_{•1} = (1 - x1/n1)*N1• + (x2/n2)*N2•"""
    p1_hat = x1 / n1 if n1 > 0 else 0.
    p2_hat = x2 / n2 if n2 > 0 else 0.
    return (1 - p1_hat) * N1 + p2_hat * N2


# ---------------------------------------------------------------------------
# Optimal allocation ratio (λ_opt)
# ---------------------------------------------------------------------------

def optimal_lambda(x1, n1, x2, n2, N1, N2):
    """
    Compute λ_opt using posterior means p̃1, p̃2.
    λ_opt = (N1 * sqrt(p̃1*(1-p̃1))) / (N2 * sqrt(p̃2*(1-p̃2)))
    """
    p1_tilde = (x1 + .5) / (n1 + 1)
    p2_tilde = (x2 + .5) / (n2 + 1)

    num = N1 * (p1_tilde * (1 - p1_tilde))**.5
    den = N2 * (p2_tilde * (1 - p2_tilde))**.5

    return num / den if den > 0 else 1.


# ---------------------------------------------------------------------------
# Interactive sampling prompt
# ---------------------------------------------------------------------------

def prompt_sample(stratum):
    """Ask for the reference class of one unit from the selected stratum."""
    while True:
        label = input(f"Sample one unit from mapped Class {stratum}. Enter its reference class [1/2]: ").strip()
        if label in {"1", "2"}:
            return int(label)
        print("Please enter 1 or 2 for the same unit.")


# ---------------------------------------------------------------------------
# Main algorithm  (Algorithm 1)
# ---------------------------------------------------------------------------

def checkpoint_path(N1, N2, delta, alpha, simulate, true_p1=None, true_p2=None, seed=None):
    name = f"N1={N1}_N2={N2}_delta={delta}_alpha={alpha}"
    if simulate:
        name += f"_simulate_p1={true_p1}_p2={true_p2}_seed={seed}"
    return Path(f"{name}.checkpoint.json")


def save_checkpoint(path, state):
    tmp = NamedTemporaryFile(mode="w", dir=path.parent, delete=False, encoding="utf-8")
    temporary_path = Path(tmp.name)
    try:
        with tmp:
            json.dump(state, tmp)
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def load_checkpoint(path):
    return json.loads(path.read_text())


def maybe_resume_checkpoint(path):
    if not path.exists():
        return None

    while True:
        ans = input(
            f"Found interrupted run checkpoint:\n  {path}\n"
            "Resume from saved state? [y/n]: "
        ).strip().lower()

        if ans in {"y", "yes"}:
            return load_checkpoint(path)
        if ans in {"n", "no"}:
            path.unlink(missing_ok=True)
            return None

        print("Please enter y or n.")


def estimate_area(N1, N2, delta, alpha, simulate=None, checkpoint_file=None,
                  resume_state=None, *, record_history=True):
    """Estimate Class 1 area. An optional simulator supplies a reference class per unit."""
    state = resume_state if resume_state is not None else {}
    n1 = state.get("n1_total", 0)
    n2 = state.get("n2_total", 0)
    x1 = state.get("x1_total", 0)
    x2 = state.get("x2_total", 0)
    history = list(state.get("history", ()))

    print("Class 1 Area Estimation via Adaptive Stratified Sampling")
    print(f"  N₁ = {N1:,}   N₂ = {N2:,}   δ = {delta}   α = {alpha}")

    while True:
        if n1 == 0:
            stratum = 1
        elif n2 == 0:
            stratum = 2
        else:
            estimate = point_estimate(x1, n1, x2, n2, N1, N2)
            lower, upper = credible_interval(x1, n1, x2, n2, N1, N2, alpha)
            target_lower = estimate / (1 + delta)
            target_upper = estimate / (1 - delta)
            achieved = lower >= target_lower and upper <= target_upper

            print(f"\nAfter {n1 + n2:,} observations (n₁ = {n1:,}, n₂ = {n2:,}):")
            print(f"  Misclassifications: x₁ = {x1:,}, x₂ = {x2:,}")
            print(f"  Class 1 area estimate: {estimate:,.1f}")
            print(f"  {(1 - alpha) * 100:g}% credible interval: [{lower:,.1f}, {upper:,.1f}]")
            print(f"  Precision target: [{target_lower:,.1f}, {target_upper:,.1f}]")

            if record_history:
                history.append({
                    "iteration": n1 + n2, "n1": n1, "n2": n2, "x1": x1, "x2": x2,
                    "Ndot1_hat": estimate, "Ndot1_L": lower, "Ndot1_U": upper,
                    "achieved": achieved,
                })
            if achieved:
                print("Precision target reached.")
                if checkpoint_file is not None:
                    checkpoint_file.unlink(missing_ok=True)
                return estimate, lower, upper, history

            target_ratio = optimal_lambda(x1, n1, x2, n2, N1, N2)
            stratum = 1 if n1 / n2 < target_ratio else 2

        if simulate is None:
            label = prompt_sample(stratum)
        else:
            label = simulate(stratum)
            if label not in (1, 2):
                raise ValueError("The simulated reference class must be 1 or 2.")
            print(f"Sampled mapped Class {stratum}. Reference class: {label}.")

        if stratum == 1:
            n1 += 1
            x1 += int(label != stratum)
        else:
            n2 += 1
            x2 += int(label != stratum)

        if checkpoint_file is not None:
            # Save the label before computing its interval so it survives interruption.
            state = {"n1_total": n1, "n2_total": n2, "x1_total": x1, "x2_total": x2}
            if record_history:
                state["history"] = history
            save_checkpoint(checkpoint_file, state)


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Sequential stratified sampling for rare-class area estimation.\n\n"
            "Label one unit from each mapped class. The tool then selects one unit\n"
            "at a time and updates the area estimate until it meets the precision target."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  # Interactive mode:\n"
            "  python estimate_area.py --N1 5000 --N2 95000 --delta 0.1 --alpha 0.05\n\n"
            "  # Simulation mode (random oracle, for testing):\n"
            "  python estimate_area.py --N1 5000 --N2 95000 --delta 0.1 --alpha 0.1 "
            "--simulate --true-p1 0.05 --true-p2 0.02\n"
        ),
    )
    parser.add_argument("--N1", type=int, required=True,
                        help="Mapped area of Class 1 (rare class), in map units (e.g. pixels).")
    parser.add_argument("--N2", type=int, required=True,
                        help="Mapped area of Class 2 (background class), in map units.")
    parser.add_argument("--delta", type=float, default=0.1,
                        help="Relative precision target δ  (default: 0.1).")
    parser.add_argument("--alpha", type=float, default=0.05,
                        help="Significance level α for the credible interval (default: 0.05).")

    # Simulation / testing mode
    sim_group = parser.add_argument_group("simulation / testing (non-interactive)")
    sim_group.add_argument("--simulate", action="store_true",
                           help="Run in simulation mode: a random oracle answers sampling queries.")
    sim_group.add_argument("--true-p1", type=float, default=0.1,
                           help="True misclassification rate for mapped Class 1 (simulation only).")
    sim_group.add_argument("--true-p2", type=float, default=0.05,
                           help="True misclassification rate for mapped Class 2 (simulation only).")
    sim_group.add_argument("--seed", type=int, default=666,
                           help="Random seed for simulation (default: 666).")

    return parser.parse_args()


def main():
    args = parse_args()

    # Validate inputs
    if args.N1 <= 0 or args.N2 <= 0:
        print("Error: N1 and N2 must be positive integers.", file=sys.stderr)
        sys.exit(1)
    if not (0 < args.delta < 1):
        print("Error: delta must be in (0, 1).", file=sys.stderr)
        sys.exit(1)
    if not (0 < args.alpha < 1):
        print("Error: alpha must be in (0, 1).", file=sys.stderr)
        sys.exit(1)

    if args.simulate:
        if not (0 <= args.true_p1 <= 1):
            print("Error: true-p1 must be in [0, 1].", file=sys.stderr)
            sys.exit(1)
        if not (0 <= args.true_p2 <= 1):
            print("Error: true-p2 must be in [0, 1].", file=sys.stderr)
            sys.exit(1)

    try:
        checkpoint_file = checkpoint_path(
            N1=args.N1,
            N2=args.N2,
            delta=args.delta,
            alpha=args.alpha,
            simulate=args.simulate,
            true_p1=args.true_p1 if args.simulate else None,
            true_p2=args.true_p2 if args.simulate else None,
            seed=args.seed if args.simulate else None,
        )
        resume_state = maybe_resume_checkpoint(checkpoint_file)
        simulate_fn = None
        if args.simulate:
            generator = np.random.PCG64(args.seed)
            if resume_state is not None:
                # Each reference label consumes exactly one uniform draw from PCG64.
                generator.advance(resume_state["n1_total"] + resume_state["n2_total"])
            rng = np.random.Generator(generator)

            def simulate_fn(stratum):
                error_rate = args.true_p1 if stratum == 1 else args.true_p2
                return 3 - stratum if rng.random() < error_rate else stratum

            print(f"[Simulation mode] True p₁ = {args.true_p1}, p₂ = {args.true_p2}, seed = {args.seed}")
            true_area = (1 - args.true_p1) * args.N1 + args.true_p2 * args.N2
            print(f"[Simulation mode] True Class 1 area = {true_area:,.1f}")

        estimate_area(
            N1=args.N1,
            N2=args.N2,
            delta=args.delta,
            alpha=args.alpha,
            simulate=simulate_fn,
            checkpoint_file=checkpoint_file,
            resume_state=resume_state,
            record_history=False,
        )
    except KeyboardInterrupt:
        print("\n\nInterrupted by user.")
        sys.exit(0)


if __name__ == "__main__":
    main()
