import argparse
import json
import math
import os
import sys
from datetime import datetime, timezone

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import scipy.stats

from src.segmentation import config
from src.segmentation.provenance import git_state

ALPHA = 0.05
NON_INFERIORITY_MARGIN = 0.05
DP = "dp_calibrated"
DP_NO_COHERENCE = "dp_no_coherence"
DP_QUADRATIC = "dp_quadratic"
BASELINE = "baseline"


def holm(p_values):
    order = sorted(range(len(p_values)), key=lambda i: p_values[i])
    adjusted = [0.0] * len(p_values)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (len(p_values) - rank) * p_values[index]))
        adjusted[index] = running
    return adjusted


def rank_biserial(differences):
    nonzero = differences[differences != 0]
    if len(nonzero) == 0:
        return 0.0
    ranks = scipy.stats.rankdata(np.abs(nonzero))
    positive = ranks[nonzero > 0].sum()
    negative = ranks[nonzero < 0].sum()
    return float((positive - negative) / ranks.sum())


def paired_less(treatment, control):
    treatment = np.asarray(treatment, dtype=float)
    control = np.asarray(control, dtype=float)
    differences = treatment - control
    n = len(differences)
    summary = {
        "n": n,
        "treatment_mean": float(treatment.mean()),
        "control_mean": float(control.mean()),
        "mean_difference": float(differences.mean()),
        "median_difference": float(np.median(differences)),
        "treatment_better": int((differences < 0).sum()),
        "ties": int((differences == 0).sum()),
        "rank_biserial": rank_biserial(differences),
    }
    if n >= 2 and differences.std(ddof=1) > 0:
        interval = scipy.stats.t.interval(0.95, n - 1, loc=differences.mean(), scale=scipy.stats.sem(differences))
        summary["mean_difference_ci95"] = [float(interval[0]), float(interval[1])]
    else:
        summary["mean_difference_ci95"] = None
    if n >= 3 and differences.std(ddof=1) > 0:
        wilcoxon = scipy.stats.wilcoxon(differences, alternative="less", zero_method="wilcox")
        t_test = scipy.stats.ttest_rel(treatment, control, alternative="less")
        summary.update(
            test="Wilcoxon de rangos con signo (unilateral)",
            statistic=float(wilcoxon.statistic),
            p_value=float(wilcoxon.pvalue),
            sensitivity_t_p_value=float(t_test.pvalue),
            shapiro_p_value=float(scipy.stats.shapiro(differences).pvalue),
        )
    else:
        summary.update(shapiro_p_value=None, test=None, statistic=None, p_value=None, sensitivity_t_p_value=None)
    return summary


def non_inferiority(treatment, control, margin=NON_INFERIORITY_MARGIN):
    log_ratio = np.log(np.asarray(treatment, dtype=float) / np.asarray(control, dtype=float))
    bound = math.log1p(margin)
    n = len(log_ratio)
    summary = {
        "n": n,
        "margin": margin,
        "geometric_mean_ratio": float(np.exp(log_ratio.mean())),
        "max_ratio": float(np.exp(log_ratio.max())),
    }
    if n >= 2 and log_ratio.std(ddof=1) > 0:
        upper = log_ratio.mean() + scipy.stats.t.ppf(1 - ALPHA, n - 1) * scipy.stats.sem(log_ratio)
        test = scipy.stats.ttest_1samp(log_ratio, bound, alternative="less")
        summary.update(ratio_upper_one_sided_95=float(math.exp(upper)), p_value=float(test.pvalue),
                       non_inferior=bool(upper < bound))
    else:
        summary.update(ratio_upper_one_sided_95=float(np.exp(log_ratio.max())), p_value=None,
                       non_inferior=bool(log_ratio.max() < bound))
    return summary


def benchmark_values(benchmark, lmax, method, field):
    values = []
    for document in benchmark["documents"]:
        row = document["by_lmax"][str(lmax)][method]
        if field in ("pk", "window_diff", "f1_tolerance_2"):
            values.append(row["boundaries"][field])
        else:
            values.append(row[field])
    return values


def mean_over_lmax(benchmark, lmax_values, method, field):
    per_lmax = np.array([benchmark_values(benchmark, lmax, method, field) for lmax in lmax_values])
    return per_lmax.mean(axis=0)


def measured_latency(efficiency, lmax, method):
    by_document = {row["document"]: row["latency_ms"]
                   for row in efficiency["summary"][str(lmax)][method]["documents"]}
    return by_document


def analyze(benchmark, efficiency=None):
    lmax_values = benchmark["params"]["lmax"]
    result = {"h1_calls": {}, "h1_latency_vs_baseline": {}, "h1_latency_vs_quadratic": {},
              "h2_pk_vs_no_coherence": {}, "secondary_pk_vs_baseline": {}}
    for lmax in lmax_values:
        key = str(lmax)
        dp_calls = benchmark_values(benchmark, lmax, DP, "num_calls")
        result["h1_calls"][key] = {
            "dp_calls": dp_calls,
            "baseline_calls": benchmark_values(benchmark, lmax, BASELINE, "num_calls"),
            "dp_no_coherence_calls": benchmark_values(benchmark, lmax, DP_NO_COHERENCE, "num_calls"),
        }
        if efficiency is not None:
            dp_latency = measured_latency(efficiency, lmax, DP)
            baseline_latency = measured_latency(efficiency, lmax, BASELINE)
            quadratic_latency = measured_latency(efficiency, lmax, DP_QUADRATIC)
            shared = sorted(set(dp_latency) & set(baseline_latency))
            source = "measured"
            dp_values = [dp_latency[d] for d in shared]
            baseline_values = [baseline_latency[d] for d in shared]
            quadratic_shared = sorted(set(dp_latency) & set(quadratic_latency))
            quadratic_pair = ([dp_latency[d] for d in quadratic_shared], [quadratic_latency[d] for d in quadratic_shared])
        else:
            source = "predicted"
            dp_values = benchmark_values(benchmark, lmax, DP, "predicted_latency_ms")
            baseline_values = benchmark_values(benchmark, lmax, BASELINE, "predicted_latency_ms")
            quadratic_pair = (dp_values, benchmark_values(benchmark, lmax, DP_QUADRATIC, "predicted_latency_ms"))
        result["h1_latency_vs_baseline"][key] = {"source": source, **non_inferiority(dp_values, baseline_values)}
        result["h1_latency_vs_quadratic"][key] = {"source": source, **paired_less(*quadratic_pair)}
        result["h2_pk_vs_no_coherence"][key] = paired_less(benchmark_values(benchmark, lmax, DP, "pk"),
                                                            benchmark_values(benchmark, lmax, DP_NO_COHERENCE, "pk"))
        result["secondary_pk_vs_baseline"][key] = paired_less(benchmark_values(benchmark, lmax, DP, "pk"),
                                                               benchmark_values(benchmark, lmax, BASELINE, "pk"))
    result["h2_primary_mean_pk_over_lmax"] = paired_less(
        mean_over_lmax(benchmark, lmax_values, DP, "pk"),
        mean_over_lmax(benchmark, lmax_values, DP_NO_COHERENCE, "pk"),
    )
    for family in ("h2_pk_vs_no_coherence", "secondary_pk_vs_baseline", "h1_latency_vs_quadratic"):
        keys = [k for k, v in result[family].items() if v.get("p_value") is not None]
        for k, adjusted in zip(keys, holm([result[family][k]["p_value"] for k in keys])):
            result[family][k]["p_value_holm"] = adjusted
            result[family][k]["significant"] = adjusted < ALPHA
    return result


def print_summary(result):
    primary = result["h2_primary_mean_pk_over_lmax"]
    print(f"H2 principal (Pk medio de los lmax, por documento): DP {primary['treatment_mean']:.3f} vs "
          f"sin coherencia {primary['control_mean']:.3f}; mejor en {primary['treatment_better']}/{primary['n']}; "
          f"{primary['test']}, p={primary['p_value']}")
    for lmax, row in result["h2_pk_vs_no_coherence"].items():
        latency = result["h1_latency_vs_baseline"][lmax]
        secondary = result["secondary_pk_vs_baseline"][lmax]
        print(f"\nlmax = {lmax}")
        print(f"  H1 latencia DP/Baseline ({latency['source']}): razón media {latency['geometric_mean_ratio']:.3f}, "
              f"cota superior 95 % {latency['ratio_upper_one_sided_95']:.3f}, no inferior: {latency['non_inferior']}")
        print(f"  H2 Pk DP vs DP sin coherencia: {row['treatment_mean']:.3f} vs {row['control_mean']:.3f}, "
              f"mejor en {row['treatment_better']}/{row['n']}, {row['test']}, p Holm={row.get('p_value_holm')}")
        print(f"  Secundaria Pk DP vs Baseline: {secondary['treatment_mean']:.3f} vs {secondary['control_mean']:.3f}, "
              f"mejor en {secondary['treatment_better']}/{secondary['n']}, p Holm={secondary.get('p_value_holm')}")


def main():
    parser = argparse.ArgumentParser(description="Contraste de la hipótesis operativa (DEC-21)")
    parser.add_argument("--benchmark", required=True)
    parser.add_argument("--efficiency", default=None)
    parser.add_argument("--output", default=os.path.join(config.OUTPUTS_DIR, "statistical_results.json"))
    args = parser.parse_args()

    with open(args.benchmark, encoding="utf-8") as handle:
        benchmark = json.load(handle)
    efficiency = None
    if args.efficiency:
        with open(args.efficiency, encoding="utf-8") as handle:
            efficiency = json.load(handle)
    result = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        **git_state(),
        "benchmark": os.path.relpath(os.path.abspath(args.benchmark), config.ROOT_DIR),
        "efficiency": os.path.relpath(os.path.abspath(args.efficiency), config.ROOT_DIR) if args.efficiency else None,
        "corpus": benchmark["corpus"],
        "split": benchmark["split"],
        "corpus_sha256": benchmark["corpus_sha256"],
        "alpha": ALPHA,
        "non_inferiority_margin": NON_INFERIORITY_MARGIN,
        "multiple_comparisons": "Holm por familia de contrastes (un contraste por lmax)",
        **analyze(benchmark, efficiency),
    }
    print_summary(result)
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
    print(f"\nGuardado en {args.output}")


if __name__ == "__main__":
    main()
