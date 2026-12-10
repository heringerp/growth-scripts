#!/usr/bin/env python3

import argparse
import logging
import sys

import numpy as np
import numpy.typing as npt
from scipy.optimize import curve_fit
from scipy.stats import binom

# hist: list[int] -> containing n entries, 1..=n at idx 0..n

logger = logging.getLogger(__name__)


# Takes in a histogram and returns a growth table
def calc_growth(hist: npt.NDArray) -> npt.NDArray:
    n = len(hist)

    hist_arr = np.asarray(hist[:n], dtype=np.float64)
    growth = np.empty(n, dtype=np.float64)
    ratio = np.ones(n, dtype=np.float64)
    numerator = np.arange(n - 1, -1, -1, dtype=np.float64)
    for m in range(1, n + 1):
        denominator = n - m + 1
        ratio *= numerator / denominator
        numerator -= 1
        growth[m - 1] = np.sum(hist_arr * (1.0 - ratio))
    return growth


def get_hist(filename: str) -> npt.NDArray:
    hist = []
    with open(filename, "r") as f:
        for line in f:
            # Skip comment and header lines
            if line.startswith(("#", "panacus", "count")):
                continue
            if not line.strip():
                continue
            fields = line.strip().split()
            count = int(fields[0])
            value = int(fields[1])
            hist.append((count, value))

    max_hist_entry = max([x for x, y in hist if y > 0])
    hist = dict(hist)
    hist_list = [0] * max_hist_entry
    hist_list = [hist[idx + 1] for idx in range(len(hist_list))]
    hist = np.array(hist_list)
    return hist


def print_growth(growth: npt.NDArray):
    print(f"# {' '.join(sys.argv)}")
    for idx, growth_value in enumerate(growth):
        print(f"{idx + 1}\t{int(growth_value)}")


def calc(args):
    filename = args.filename

    hist = get_hist(filename)
    growth = calc_growth(hist)
    print_growth(growth)


def predict_good_toulmin(hist: npt.NDArray, factor=1.9) -> npt.NDArray:
    index = np.arange(1, len(hist) + 1)
    n = int(max(index))

    # Good-Toulmin needs factors from n..=N (predict_n), we calculate
    # these by first constructing the range of needed indices (t_star)
    # and then constructing lambda_val which are the factors
    predict_n = int(n * factor)
    t_star = np.arange(1, predict_n - n + 1)
    lambda_val = 1.0 + t_star / n
    logger.info(f"GT:  {n + 1} - {predict_n}")

    d = hist.sum()
    powers = (1 - lambda_val[:, np.newaxis]) ** index
    d_new = powers @ hist
    d_hat = d - d_new

    # Calc pre-existing growth and prepend it
    growth = calc_growth(hist)

    return np.concatenate((growth, d_hat))


def predict_smoothed_good_toulmin(hist: npt.NDArray, factor=1.9) -> npt.NDArray:
    index = np.arange(1, len(hist) + 1)
    n = np.sum(hist * index)
    # n = int(max(index))
    # s_obs = np.sum(hist)
    # signs = (-1) ** (index - 1)
    new_growths = []
    target = int(factor * int(max(index)))
    start = int(max(index))
    logger.info(f"SGT: {start + 1} - {target}, n = {n}")
    for x in range(start + 1, target):
        t = (x - start) / start
        # if t > 1:
        #     q = 2.0 / (t + 2.0)
        #     # k = max(1, int(1.2 * np.log2(n * t**2 / (t - 1))))
        #     k = max(
        #         1,
        #         int(0.5 * np.log(n * t**2 / (t - 1)) / np.log(3.0)),
        #     )
        #     prob_l_ge_i = binom.sf(index - 1, k, q)
        #     sgt_terms = signs * (t**index) * hist * prob_l_ge_i
        # else:
        #     sgt_terms = signs * (t**index) * hist
        # u_hat = np.sum(sgt_terms)
        # growth_t = s_obs + u_hat
        growth_t = smoothed_good_toulmin_stable(hist, t)
        new_growths.append(growth_t)

    new_growths = np.array(new_growths)
    growth = calc_growth(hist)
    return np.concatenate((growth, new_growths))


def _sgt_at_int_L(f: np.ndarray, lam: float, L: int) -> tuple[float, float]:
    """Returns (U_hat, variance) for an integer smoothing order L."""
    if lam <= 0 or len(f) == 0:
        return 0.0, 0.0

    k_vals = np.arange(1, len(f) + 1)
    signs = (-1) ** (k_vals - 1)

    if lam <= 1.0:
        weights = lam**k_vals
        u_hat = float(np.sum(signs * weights * f))
        var_hat = float(np.sum((weights**2) * f))
        return u_hat, var_hat

    p = 2.0 / (lam + 2.0)
    L_trunc = min(L, len(f))
    k_sub = k_vals[:L_trunc]
    weights = (lam**k_sub) * binom.sf(k_sub - 1, L, p)

    u_hat = float(np.sum(signs[:L_trunc] * weights * f[:L_trunc]))
    var_hat = float(np.sum((weights**2) * f[:L_trunc]))
    return u_hat, var_hat


def smoothed_good_toulmin_stable(
    f_k: np.ndarray,
    lambda_target: float,
    max_rel_se: float = 0.01,
) -> float:
    """
    SGT with q = 2 / (t + 2), fractional-L interpolation, and a plug-in
    relative standard error cap to prevent variance blow-up at large lambda.
    """
    logger.info("Calling out to SGTS")
    f = np.asarray(f_k, dtype=np.float64)
    s_obs = float(np.sum(f))
    if lambda_target <= 1.0:
        u_hat, _ = _sgt_at_int_L(f, lambda_target, L=1)
        return s_obs + u_hat

    k_vals = np.arange(1, len(f) + 1)
    u_inc = float(np.sum(k_vals * f))

    # Continuous theoretical L using total incidences
    L_float = max(
        1.0,
        np.log(u_inc * lambda_target**2 / (lambda_target - 1.0)) / (2.0 * np.log(3.0)),
    )
    L_low = int(np.floor(L_float))
    alpha = L_float - L_low

    # Step up L only while plug-in relative SE stays within budget
    best_u, best_var = _sgt_at_int_L(f, lambda_target, L=1)
    for L in range(2, L_low + 1):
        u_curr, var_curr = _sgt_at_int_L(f, lambda_target, L=L)
        rel_se = np.sqrt(var_curr) / max(1.0, s_obs + u_curr)
        if rel_se > max_rel_se:
            return s_obs + best_u
        best_u, best_var = u_curr, var_curr

    # Blend L_low and L_low + 1 if the fractional step also fits the SE budget
    u_high, var_high = _sgt_at_int_L(f, lambda_target, L=L_low + 1)
    u_blend = (1.0 - alpha) * best_u + alpha * u_high
    var_blend = ((1.0 - alpha) ** 2) * best_var + (alpha**2) * var_high

    if np.sqrt(var_blend) / max(1.0, s_obs + u_blend) <= max_rel_se:
        return s_obs + u_blend
    return s_obs + best_u


def predict_power_law(hist: npt.NDArray, factor=1.9) -> npt.NDArray:
    index = np.arange(1, len(hist) + 1)
    n = int(max(index))
    predict_n = int(n * factor)

    growth = calc_growth(hist)
    f_new = np.insert(np.diff(growth), 0, np.nan)

    mask = f_new > 0
    start_idx = min(10, sum(mask) // 2)
    x = index[mask][start_idx:]
    y = f_new[mask][start_idx:]
    ln_x = np.log(x)
    ln_y = np.log(y)

    ln_N = np.log(np.arange(1, predict_n + 1))

    ln_params, _ = curve_fit(lambda x, *p: p[0] - p[1] * x, ln_x, ln_y, p0=[10.0, 1.0])
    pred = np.exp(ln_params[0] - ln_params[1] * ln_N)
    d_values = pred.cumsum()[:]
    return d_values


def get_excess(index: npt.NDArray, hist: npt.NDArray) -> float:
    x = index[1:]
    y = hist[1:]
    params, _ = curve_fit(
        lambda curr_x, *p: p[0] * np.pow(curr_x, -p[1]), x, y, p0=[100.0, 1.0]
    )
    pred = params[0] * np.pow(index, -params[1])
    excess = hist[0] - np.round(pred[0])
    return excess / int(max(index))


def predict_corrected_power_law(hist: npt.NDArray, factor=1.9) -> npt.NDArray:
    index = np.arange(1, len(hist) + 1)
    n = int(max(index))
    predict_n = int(n * factor)

    excess = get_excess(index, hist)
    print(f"# {int(excess)} {int(excess * n)} {int(excess * n / hist[0] * 100)}")

    # Modify hist to remove excess
    hist[0] = hist[0] - excess * n

    growth = calc_growth(hist)
    f_new = np.insert(np.diff(growth), 0, np.nan)

    mask = f_new > 0
    start_idx = min(10, sum(mask) // 2)
    logger.info(f"{start_idx}")
    x = index[mask][start_idx:]
    y = f_new[mask][start_idx:]
    ln_x = np.log(x)
    ln_y = np.log(y)
    logger.info(f"{x} | {y}")

    ln_N = np.log(np.arange(1, predict_n + 1))

    ln_params, _ = curve_fit(lambda x, *p: p[0] - p[1] * x, ln_x, ln_y, p0=[10.0, 1.0])
    pred = np.exp(ln_params[0] - ln_params[1] * ln_N)

    # Add excess back in
    pred = pred + excess
    d_values = pred.cumsum()[:]
    return d_values


def predict_adaptive_power_law(hist: npt.NDArray, factor=1.9) -> npt.NDArray:
    index = np.arange(1, len(hist) + 1)
    n = int(max(index))
    predict_n = int(n * factor)

    excess = get_excess(index, hist)
    print(f"# {int(excess)} {int(excess * n)} {int(excess * n / hist[0] * 100)}")

    # Modify hist to remove excess only if greater than threshold
    threshold = 0.15
    is_threshold_reached = excess * n / hist[0] > threshold
    if is_threshold_reached:
        hist[0] = hist[0] - excess * n

    growth = calc_growth(hist)
    f_new = np.insert(np.diff(growth), 0, np.nan)

    mask = f_new > 0
    start_idx = min(10, sum(mask) // 2)
    x = index[mask][start_idx:]
    y = f_new[mask][start_idx:]
    ln_x = np.log(x)
    ln_y = np.log(y)

    ln_N = np.log(np.arange(1, predict_n + 1))

    ln_params, _ = curve_fit(lambda x, *p: p[0] - p[1] * x, ln_x, ln_y, p0=[10.0, 1.0])
    pred = np.exp(ln_params[0] - ln_params[1] * ln_N)

    # Add excess back in
    if is_threshold_reached:
        pred = pred + excess

    d_values = pred.cumsum()[:]
    return d_values


def predict(args):
    filename = args.filename

    hist = get_hist(filename)
    if args.method == "good-toulmin":
        growth = predict_good_toulmin(hist, factor=args.factor)
    elif args.method == "power-law":
        growth = predict_power_law(hist, factor=args.factor)
    elif args.method == "corrected-power-law":
        growth = predict_corrected_power_law(hist, factor=args.factor)
    elif args.method == "adaptive-power-law":
        growth = predict_adaptive_power_law(hist, factor=args.factor)
    elif args.method == "smoothed-good-toulmin":
        growth = predict_smoothed_good_toulmin(hist, factor=args.factor)

    print_growth(growth)


def main():
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    parser = argparse.ArgumentParser(
        prog="hist2growth",
        description="Takes a histogram in the form that panacus generates and converts it into a growth table",
    )
    parser.add_argument("filename")
    subparsers = parser.add_subparsers(required=True, help="subcommand help")
    parser_calc = subparsers.add_parser(
        "calc", help="Calculates the growth curve for this hist"
    )
    parser_calc.set_defaults(func=calc)

    parser_predict = subparsers.add_parser(
        "predict", help="Tries to predict the growth curve for this hist"
    )
    parser_predict.add_argument(
        "-f",
        "--factor",
        type=float,
        required=True,
        help="Factor to which the growth curve should be extrapolated to, e.g. -f 2 will predict the growth for 2 times the original sample size",
    )
    parser_predict.add_argument(
        "-m",
        "--method",
        choices=[
            "good-toulmin",
            "power-law",
            "corrected-power-law",
            "adaptive-power-law",
            "smoothed-good-toulmin",
        ],
        required=True,
        help="Method which should be used to predict the growth curve",
    )
    parser_predict.set_defaults(func=predict)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
