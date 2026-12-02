#!/usr/bin/env python3
"""Generate a LaTeX hyperparameter-tuning table from an Ax JSON summary."""

import argparse
import json
import math
import sys
from pathlib import Path


BYTES_PER_MIB = 1024 ** 2
OBJECTIVES = (
    ("training_time", "lower"),
    ("training_memory", "lower"),
    ("validation_loss", "lower"),
    ("validation_fields_correct", "higher"),
    ("inference_time", "lower"),
)


def finite(value):
    try:
        return value is not None and math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def objective_value(trial, name):
    """Read an objective from top-level summary data or its benchmark fallback."""
    value = trial.get("objectives", {}).get(name)
    if value is not None:
        return float(value) if finite(value) else None

    benchmark = trial.get("benchmark", {})
    training = benchmark.get("training", {})
    validation = benchmark.get("validation_inference", {})
    inference = benchmark.get("inference", {})
    value = {
        "training_time": training.get("seconds"),
        "training_memory": training.get("peak_memory_allocated_bytes"),
        "validation_loss": training.get("final_validation_loss"),
        "validation_fields_correct": validation.get("scores", {}).get("fields_correct"),
        "inference_time": inference.get("wall_ms", {}).get("mean"),
    }.get(name)
    return float(value) if finite(value) else None


def metric_value(trial, name):
    value = objective_value(trial, name)
    if value is None:
        return None
    if name == "training_memory":
        return value / BYTES_PER_MIB
    return value * 100 if name == "validation_fields_correct" else value


def completed_trials(report):
    return [
        trial for trial in report.get("trials", [])
        if trial.get("status") == "completed"
    ]


def pareto_trial_indices(report):
    pareto = report.get("ax_pareto_optimal_parameters", {})
    entries = pareto.get("trials", {})
    if isinstance(entries, dict):
        indices = set()
        for key in entries:
            try:
                indices.add(int(key))
            except (TypeError, ValueError):
                continue
        return indices
    return set()


def best_trial(report, trials):
    """Choose a representative optimum by normalized, equal-weight objective score."""
    pareto_indices = pareto_trial_indices(report)
    candidates = [
        trial for trial in trials
        if trial.get("trial_index") in pareto_indices
    ] or trials

    configured = report.get("search", {}).get("objectives", {})
    objectives = [
        (name, direction)
        for name, direction in OBJECTIVES
        if name in configured
    ] or list(OBJECTIVES)

    valid = [
        trial for trial in candidates
        if all(metric_value(trial, name) is not None for name, _ in objectives)
    ]
    if not valid:
        return None

    ranges = {}
    for name, _ in objectives:
        values = [metric_value(trial, name) for trial in valid]
        ranges[name] = (min(values), max(values))

    def score(trial):
        costs = []
        for name, direction in objectives:
            low, high = ranges[name]
            value = metric_value(trial, name)
            normalized = 0.0 if high == low else (value - low) / (high - low)
            costs.append(normalized if direction == "lower" else 1 - normalized)
        return sum(costs) / len(costs)

    return min(valid, key=score)


def trial_scores(report, trials):
    configured = report.get("search", {}).get("objectives", {})
    objectives = [
        (name, direction)
        for name, direction in OBJECTIVES
        if name in configured
    ] or list(OBJECTIVES)
    valid = [
        trial for trial in trials
        if all(metric_value(trial, name) is not None for name, _ in objectives)
    ]
    if not valid:
        return []

    ranges = {}
    for name, _ in objectives:
        values = [metric_value(trial, name) for trial in valid]
        ranges[name] = (min(values), max(values))

    def score(trial):
        costs = []
        for name, direction in objectives:
            low, high = ranges[name]
            value = metric_value(trial, name)
            normalized = 0.0 if high == low else (value - low) / (high - low)
            costs.append(normalized if direction == "lower" else 1 - normalized)
        return sum(costs) / len(costs)

    return sorted(((score(trial), trial) for trial in valid), key=lambda item: item[0])


def acceleration_name(report):
    optimizations = report.get("search", {}).get(
        "optimizations", report.get("enhancements", {})
    )
    names = [
        name for enabled, name in (
            (optimizations.get("lora"), "LoRA"),
            (optimizations.get("kvcache"), "KV cache"),
            (optimizations.get("flash_attention") or optimizations.get("flash"),
             "FlashAttention"),
        )
        if enabled
    ]
    if names:
        return " + ".join(names)
    backend = report.get("search", {}).get(
        "backend", report.get("attention_backend", "eager")
    )
    return "Eager" if backend == "eager" else str(backend)


def comparison_metrics(report, trial=None):
    benchmark = trial.get("benchmark", {}) if trial else report
    inference = benchmark.get("inference", {})
    time_ms = inference.get("wall_ms", {}).get("mean")
    if not finite(time_ms) and trial:
        time_ms = objective_value(trial, "inference_time")
    memory_bytes = inference.get("peak_memory_allocated_bytes")
    if not finite(memory_bytes):
        memory_bytes = benchmark.get("peak_memory", {}).get("inference_allocated_bytes")
    return (
        float(time_ms) if finite(time_ms) else None,
        float(memory_bytes) / BYTES_PER_MIB if finite(memory_bytes) else None,
    )


def table_parameter_columns(report):
    search = report.get("search", {})
    parameters = search.get("search_parameters", {})
    common = {"learning_rate", "batch_size", "length"}
    columns = [
        (name, {
            "rank": "LoRA rank",
            "alpha": r"LoRA $\alpha$",
        }.get(name, name.replace("_", " ").title()))
        for name in parameters if name not in common
    ]
    optimizations = search.get("optimizations", report.get("enhancements", {}))
    fixed = search.get("fixed_parameters", report.get("config", {}))
    if optimizations.get("lora"):
        for name, label in (("rank", "LoRA rank"), ("alpha", r"LoRA $\alpha$")):
            if not any(key == name for key, _ in columns):
                columns.append((name, label))
    if optimizations.get("kvcache"):
        columns.append(("kvcache", "KV cache"))
    if optimizations.get("flash_attention") or optimizations.get("flash"):
        columns.append(("attention_backend", "Attention backend"))
    return columns, fixed


def table_parameter_value(report, trial, key, fixed):
    optimizations = report.get("search", {}).get(
        "optimizations", report.get("enhancements", {})
    )
    if key in {"rank", "alpha"} and not optimizations.get("lora"):
        return "---"
    if trial:
        value = trial.get("parameters", {}).get(key)
        if value is not None:
            return str(value)
        benchmark = trial.get("benchmark", {})
    else:
        benchmark = report

    if key == "attention_backend":
        return str(benchmark.get("attention_backend", report.get("search", {}).get("backend", "---")))
    enhancements = benchmark.get("enhancements", {})
    if key == "kvcache":
        enabled = enhancements.get("kvcache", fixed.get("kvcache"))
        return "On" if enabled else "Off" if enabled is not None else "---"
    value = fixed.get(key)
    if value is None:
        value = benchmark.get("config", {}).get(key)
    return str(value) if value is not None else "---"


def comparison_table(report, baseline_report):
    completed = completed_trials(report)
    # Include every completed trial here; the Pareto set is not appropriate
    # for identifying the worst configuration.
    scored = trial_scores(report, completed)
    if not scored:
        raise ValueError("The tuning report has no completed trials with usable objectives")
    scored_indices = {trial.get("trial_index") for _, trial in scored}
    unscored_indices = [
        trial.get("trial_index") for trial in completed
        if trial.get("trial_index") not in scored_indices
    ]
    if unscored_indices:
        raise ValueError(
            "Cannot rank all completed AX trials; missing configured objective "
            f"data for trial(s): {unscored_indices}"
        )
    best = scored[0][1]
    worst = scored[-1][1]
    method = acceleration_name(report)

    baseline_trial = None
    if baseline_report.get("trials"):
        baseline_scored = trial_scores(baseline_report, completed_trials(baseline_report))
        if not baseline_scored:
            raise ValueError("The baseline tuning report has no usable completed trials")
        baseline_trial = baseline_scored[0][1]
    baseline_time, baseline_memory = comparison_metrics(baseline_report, baseline_trial)
    if baseline_time is None or baseline_memory is None:
        raise ValueError("The baseline report must include inference time and peak inference memory")

    parameter_columns, _ = table_parameter_columns(report)
    rows = [("baseline", "Baseline", baseline_report, baseline_trial)]
    rows.extend([
        ("best", f"Best {method} configuration", report, best),
        ("worst", f"Worst {method} configuration", report, worst),
    ])

    headers = ["Run"] + [label for _, label in parameter_columns] + [
        r"\shortstack{Request\\time (ms)}",
        r"\shortstack{Speedup\\vs. baseline}",
        r"\shortstack{Peak GPU\\memory (MiB)}",
        r"\shortstack{Memory\\change}",
    ]
    columns = "@{}X" + "c" * len(parameter_columns) + "rrrr@{}"
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{4pt}",
        rf"\begin{{tabularx}}{{\linewidth}}{{{columns}}}",
        r"\toprule",
        " & ".join(headers) + r" \\",
        r"\midrule",
    ]

    for role, label, source_report, trial in rows:
        _, source_fixed = table_parameter_columns(source_report)
        if role == "baseline":
            time_ms, memory_mib = baseline_time, baseline_memory
        else:
            time_ms, memory_mib = comparison_metrics(source_report, trial)
        cells = [label]
        cells.extend(
            table_parameter_value(source_report, trial, key, source_fixed)
            for key, _ in parameter_columns
        )
        speedup = baseline_time / time_ms if finite(time_ms) and time_ms else None
        memory_change = (
            (memory_mib - baseline_memory) / baseline_memory * 100
            if finite(memory_mib) and baseline_memory else None
        )
        cells.extend([
            format_number(time_ms, 1),
            rf"${format_number(speedup, 2)}\times$" if speedup is not None else "---",
            format_number(memory_mib, 1),
            rf"${format_number(memory_change, 1)}\%$" if memory_change is not None else "---",
        ])
        if role == "best":
            cells[0] = rf"\textbf{{{label}}}"
        lines.append(" & ".join(cells) + r" \\")

    lines.extend([
        r"\bottomrule",
        r"\end{tabularx}",
        r"\caption{Baseline and best/worst AX configurations. Best and worst are selected by the equal-weight mean of normalized configured objectives. Speedup is baseline request time divided by the displayed request time; memory change is relative to the baseline.}",
        r"\end{table}",
    ])
    return lines


def escape_latex(value):
    return str(value).replace("\\", r"\textbackslash{}").replace("&", r"\&")


def format_lr(value):
    if not finite(value):
        return "--"
    value = float(value)
    if value == 0:
        return "0"
    exponent = int(math.floor(math.log10(abs(value))))
    mantissa = value / (10 ** exponent)
    return rf"${mantissa:.3g}\times10^{{{exponent}}}$"


def format_number(value, decimals=3):
    return f"{float(value):.{decimals}f}" if finite(value) else "--"


def format_accuracy(value):
    if not finite(value):
        return "--"
    percent = float(value) * 100
    return f"{percent:.2f}\\%"


def trial_objective(trial, name):
    value = objective_value(trial, name)
    if value is None:
        return None
    if name == "training_memory":
        return value / BYTES_PER_MIB
    if name == "validation_fields_correct":
        return value * 100
    return value


def generate_latex(report, highlight_index=None, baseline_report=None):
    trials = report.get("trials", [])
    completed = completed_trials(report)
    if highlight_index is None:
        selected = best_trial(report, completed)
        highlight_index = selected.get("trial_index") if selected else None

    # Rank and alpha are shown only when they occur as per-trial parameters.
    include_rank = any("rank" in trial.get("parameters", {}) for trial in trials)
    include_alpha = any("alpha" in trial.get("parameters", {}) for trial in trials)

    columns = ["r"] * 4
    if include_rank:
        columns.append("r")
    if include_alpha:
        columns.append("r")
    columns += ["r", "r", "r", "r", "r"]

    headers = [
        "Trial",
        r"\makecell{Learning\\rate}",
        r"\makecell{Batch\\size}",
        "Length",
    ]
    if include_rank:
        headers.append("Rank")
    if include_alpha:
        headers.append(r"$\alpha$")
    headers += [
        r"\makecell{Train time\\(s)}",
        r"\makecell{Train memory\\(MiB)}",
        r"\makecell{Inference time\\(s)}",
        r"\makecell{Validation\\loss}",
        r"\makecell{Validation\\accuracy (\%)}",
    ]

    lines = [
        r"\documentclass{article}",
        r"\usepackage[margin=0.5in]{geometry}",
        r"\usepackage{booktabs}",
        r"\usepackage[table]{xcolor}",
        r"\usepackage{longtable}",
        r"\usepackage{makecell}",
        r"\usepackage{tabularx}",
        r"\begin{document}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{4pt}",
        rf"\begin{{longtable}}{{{' '.join(columns)}}}",
        r"\toprule",
        " & ".join(headers) + r" \\",
        r"\midrule",
        r"\endhead",
    ]

    for trial in trials:
        index = trial.get("trial_index")
        parameters = trial.get("parameters", {})
        objectives = trial.get("objectives", {})

        cells = [str(index)]
        cells.append(format_lr(parameters.get("learning_rate")))
        cells.append(str(parameters.get("batch_size", "--")))
        cells.append(str(parameters.get("length", "--")))
        if include_rank:
            rank = parameters.get("rank")
            cells.append(str(rank) if rank is not None else "--")
        if include_alpha:
            alpha = parameters.get("alpha")
            cells.append(format_number(alpha, 1) if alpha is not None else "--")

        train_time = trial_objective(trial, "training_time")
        train_memory = trial_objective(trial, "training_memory")
        inference_time = trial_objective(trial, "inference_time")
        validation_loss = trial_objective(trial, "validation_loss")
        validation_accuracy = trial_objective(trial, "validation_fields_correct")

        cells.extend([
            format_number(train_time, 2),
            format_number(train_memory, 1),
            format_number(inference_time / 1000 if inference_time is not None else None, 2),
            format_number(validation_loss, 4),
            format_accuracy(validation_accuracy / 100 if validation_accuracy is not None else None),
        ])

        row = " & ".join(cells) + r" \\"
        if index == highlight_index:
            row = r"\rowcolor{gray!18} " + row
        lines.append(row)

    lines.extend([
        r"\bottomrule",
        rf"\end{{longtable}}",
    ])
    if baseline_report is not None:
        lines.extend(comparison_table(report, baseline_report))
    lines.append(r"\end{document}")
    return "\n".join(lines) + "\n"


def default_input():
    script_dir = Path(__file__).resolve().parent
    lora_report = script_dir / "results" / "parameter_report_lora.json"
    base_report = script_dir / "results" / "parameter_report.json"
    if lora_report.exists():
        return lora_report
    return base_report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", nargs="?", type=Path, default=None,
                        help="Ax parameter-search JSON summary")
    parser.add_argument("-o", "--output", type=Path, default=None,
                        help="Write LaTeX to this file; omit to print to stdout")
    parser.add_argument("--highlight-trial", type=int, default=None,
                        help="Trial index to highlight (default: representative Pareto/best trial)")
    parser.add_argument("--baseline", type=Path, default=None,
                        help="Optional baseline benchmark or AX summary JSON for the comparison table")
    args = parser.parse_args()

    input_path = args.input if args.input is not None else default_input()
    try:
        report = json.loads(input_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        parser.error(f"could not read {input_path}: {error}")

    baseline_report = None
    if args.baseline is not None:
        try:
            baseline_report = json.loads(args.baseline.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            parser.error(f"could not read baseline {args.baseline}: {error}")

    latex = generate_latex(report, args.highlight_trial, baseline_report)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(latex, encoding="utf-8")
        print(f"Wrote LaTeX table to {args.output}")
    else:
        sys.stdout.write(latex)


if __name__ == "__main__":
    main()
