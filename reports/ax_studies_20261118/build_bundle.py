"""Bundle completed Ax reports without modifying submitted experiment runs."""
from pathlib import Path
import hashlib
import json
import zipfile

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
EXPERIMENTS = REPO / 'transformer_syed/minGPT/experiments'
AX = EXPERIMENTS / 'ax_optimization/runs/20261116_ax_reference_v1'
E2E = EXPERIMENTS / 'flash_attention/results/e2e_restaurants/runs/20261116_e2e_ax_v1'
OWEN = EXPERIMENTS / 'multi_paradigm/results'
read = lambda p: json.loads(p.read_text())


def main():
    sources = [
        ('Basketball FP32', AX / 'basketball_fp32', 'PERFORMANCE_REVIEW'),
        ('Basketball FP16', AX / 'basketball_fp16', 'PERFORMANCE_REVIEW'),
        ('E2E restaurants FP32', E2E / 'e2e_fp32', 'PERFORMANCE_REVIEW'),
        ('E2E restaurants FP16', E2E / 'e2e_fp16', 'PERFORMANCE_REVIEW'),
        ('SMS spam FP32', AX / 'spam_fp32', 'PERFORMANCE_REVIEW'),
        ('SMS spam FP16', AX / 'spam_fp16', 'PERFORMANCE_REVIEW'),
        ('E2E optimization comparison, both precisions', E2E, 'OPTIMIZATION_COMPARISON'),
    ]
    lines = [
        '# Completed Ax studies: combined report',
        'Prepared November 23, 2026. This is a snapshot of completed reports.',
        'SMS spam FP16/FP32 are complete and included. Synthetic serving timings are separate from one-label classification quality.',
        'COMPLETE denotes measurement coverage, not universal numerical, token, or task-quality acceptance.',
        'The combined PDF is a 15-page illustrated hyperparameter report. Full report text remains in the combined Markdown; original PDFs and measurements are preserved in the ZIP.',
        'Plots, exact settings and every plotted value are included as figures/ and TUNING_*.csv; E2E_TRANSFER.csv retains exact transfer comparisons.',
        'Rebuild with: install report-requirements.txt, then run python build_bundle.py. No experiment is rerun by this builder.',
        'Combination tuning holds selected LoRA training settings fixed; a global joint optimum over training and serving is not established.',
        '', '## Included reports',
    ]
    for title, folder, stem in sources:
        status = read(folder / ('COMPARISON_STATUS.json' if stem == 'OPTIMIZATION_COMPARISON' else 'REPORT_STATUS.json'))
        assert status['status'] == 'COMPLETE', title
        assert (folder / (stem + '.pdf')).read_bytes().startswith(b'%PDF-')
        lines.append(f'- {title}: {folder.relative_to(REPO) / (stem + ".pdf")}')
    lines += ['', '## Serving confirmation coverage',
              '| Study | Passing parity | Parity mismatches |', '|---|---:|---:|']
    for title, folder, stem in sources[:6]:
        status = read(folder / 'REPORT_STATUS.json')['confirmation_status']
        lines.append(f'| {title} | {status.get("ok", 0)} | {status.get("parity_failed", 0)} |')
    lines += [
        '', '## Does Basketball FP32 match Owen\'s hyperparameter search?',
        'It shares the GPT-2 basketball task, FP32 with TF32 disabled, and use of Ax, but is not a matched replication.',
        'Dataset verification: all three frozen basketball split files reproduce the hashes in Owen\'s saved reports when converted from LF to CRLF. The hash differences are line endings, not different split contents.',
        '', '| Item | Current Basketball FP32 | Owen\'s saved multi_paradigm search |',
        '|---|---|---|',
        '| Objective | Validation NLL only; serving measured separately | Five objectives: validation loss, validation field correctness, inference time, training time, training memory |',
        '| Search budget | 90 screening attempts at 1,200 examples; 25 full-budget attempts at 9,600 examples | 20 trials per optimization setup; 300 optimizer steps per trial |',
        '| Seed handling | Search seed 42; top three candidates confirmed on 42/43/44 | Seed changes with trial index: 42 through 61 |',
        '| Learning-rate range | 0.0001 to 0.001, logarithmic | 0.00001 to 0.003, logarithmic |',
        '| Batch choices | Screening 4/8/16; full budget also 32 | 2/4/8/16 |',
        '| Padded length | Fixed 128 | 128/256/512 |',
        '| LoRA choices | Rank 2/4/8/16/32; alpha/rank 1/2/4; attention/all targets; dropout and weight decay searched | Rank 2/4/8/16/32; alpha 4/8/16/32/64 |',
        '| Attention/cache | Serving factors after training selection | Separate benchmark optimization setups, including custom attention during training when enabled |',
        '| Hardware | NVIDIA A30 | NVIDIA A100-SXM4-80GB |',
        '', 'Owen\'s search returns a predicted Pareto frontier, so it does not define one universal best configuration. The following examples use the lowest observed validation loss, not a Pareto-selected winner.',
    ]
    current = read(AX / 'basketball_fp32/ax_selection.json')
    cfg = current['configs']['best']
    lines += ['', 'Current three-seed-selected LoRA configuration: ' + json.dumps(dict(cfg, alpha=cfg['rank'] * cfg['scale']), sort_keys=True),
              'Current selected three-seed mean validation NLL: ' + str(current['confirmed_finalists'][0]['mean_validation_nll'])]
    for name in ['parameter_report_lora.json', 'parameter_report_lora_kvcache_flash.json']:
        data = read(OWEN / name)
        trials = [t for t in data['trials'] if t.get('status') == 'completed']
        best = min(trials, key=lambda t: t['objectives']['validation_loss'])
        for split in ('train', 'validation', 'test'):
            datafile = AX / f'snapshot/repo/experiments/sports/{split}.jsonl'
            crlf = datafile.read_bytes().replace(b'\r\n', b'\n').replace(b'\n', b'\r\n')
            assert hashlib.sha256(crlf).hexdigest() == best['benchmark']['data'][split + '_sha256']
        lines.append(name + ': lowest observed validation-loss configuration ' + json.dumps(best['parameters'], sort_keys=True)
                     + '; validation loss ' + str(best['objectives']['validation_loss']))
    lines += ['', 'The selected settings do not match exactly. Different objectives, training budgets, seeds, search spaces, and hardware prevent a direct claim that one search outperformed the other.',
              'Sources: experiments/multi_paradigm/parameter_search.py and results/parameter_report*.json; current ax_selection.json, trial ledgers and frozen run sources.']
    summary = '\n'.join(lines) + '\n'
    (HERE / 'README.md').write_text(summary)
    for title, folder, stem in sources:
        lines += ['', '=' * 80, '# ' + title, '=' * 80, '', (folder / (stem + '.md')).read_text()]
    combined = '\n'.join(lines) + '\n'
    (HERE / 'ALL_COMPLETED_REPORTS.md').write_text(combined)
    from readable_report import build_reading_edition
    build_reading_edition(HERE, sources, summary)
    artifacts = []
    for title, folder, stem in sources:
        for p in sorted(folder.iterdir()):
            if p.is_file() and (p.suffix in ('.pdf', '.md', '.html', '.csv') or p.name in ('REPORT_STATUS.json', 'COMPARISON_STATUS.json', 'ax_selection.json', 'selection.json', 'AX_SEARCH_STATUS.json', 'plan.json', 'serving_selection.json', 'ax_full_trials.json', 'ax_screen_trials.json')):
                # At the E2E root include comparison artifacts only, avoiding duplicate overview reports.
                if folder == E2E and not (p.name.startswith(('OPTIMIZATION_', 'COMPARISON_', 'CONDITIONAL_', 'PRECISION_'))):
                    continue
                artifacts.append(p)
    for _, folder, stem in sources:
        if stem == 'PERFORMANCE_REVIEW' and (folder / 'comparison').exists():
            artifacts.extend(sorted((folder / 'comparison').glob('*.csv')))
    manifest = {str(p.relative_to(REPO)): hashlib.sha256(p.read_bytes()).hexdigest() for p in artifacts}
    (HERE / 'SOURCE_SHA256.json').write_text(json.dumps(manifest, indent=2) + '\n')
    archive = HERE / 'ALL_COMPLETED_REPORTS.zip'
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as z:
        for name in ['README.md', 'ALL_COMPLETED_REPORTS.pdf', 'ALL_COMPLETED_REPORTS.md', 'ALL_COMPLETED_REPORTS.html', 'SOURCE_SHA256.json', 'build_bundle.py', 'readable_report.py', 'tuning_report.py', 'report-requirements.txt', 'TUNING_SUMMARY.csv', 'TUNING_JOINT.csv', 'TUNING_CONFIGS.csv', 'TUNING_SEARCH.csv', 'E2E_TRANSFER.csv']:
            z.write(HERE / name, name)
        for p in sorted((HERE / 'figures').iterdir()):
            z.write(p, 'figures/' + p.name)
        for p in artifacts:
            z.write(p, 'originals/' + str(p.relative_to(EXPERIMENTS)))
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        for p in artifacts:
            assert hashlib.sha256(z.read('originals/' + str(p.relative_to(EXPERIMENTS)))).hexdigest() == manifest[str(p.relative_to(REPO))]
    print(json.dumps({'pdf': str(HERE / 'ALL_COMPLETED_REPORTS.pdf'), 'zip': str(archive), 'original_artifacts': len(artifacts), 'verified': True}, indent=2))


if __name__ == '__main__':
    main()
