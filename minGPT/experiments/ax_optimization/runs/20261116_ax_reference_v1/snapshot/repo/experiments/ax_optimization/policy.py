"""Predeclared numerical/quality limits, versioned independently of optimization."""
POLICY = {
    'version': 'fp64-attention-reference-v1',
    'fp16_kernel_atol': 0.005, 'fp16_kernel_rtol': 0.01,
    'fp32_kernel_atol': 0.0003, 'fp32_kernel_rtol': 0.0003,
    'fp16_model_relative_l2': 0.005,
    'fp16_model_scaled_max': 0.01,
    'fp32_model_atol': 0.0003, 'fp32_model_rtol': 0.0003,
    'legacy_atol': 0.0003, 'legacy_rtol': 0.0003,
    'task_metric_drop_max': 0.01, 'validation_nll_increase_max': 0.01,
    'exact_greedy_tokens_required': True,
    'reference': 'FP64 attention on identical quantized Q/K/V; outputs cast to original operand dtype',
    'scope': 'Engineering acceptance limits, not universal error bounds or statistical noninferiority guarantees',
}


def accepts_norms(precision, relative_l2, scaled_max, finite=True):
    import math
    return bool(finite and math.isfinite(relative_l2) and math.isfinite(scaled_max)
                and relative_l2 <= POLICY[f'{precision}_model_relative_l2']
                and scaled_max <= POLICY[f'{precision}_model_scaled_max'])


def config(parameters):
    batch=int(parameters['batch'])
    return dict(method='lora',rank=int(parameters['rank']),scale=float(parameters['scale']),
        lr=float(parameters['lr']),targets=parameters['targets'],dropout=float(parameters['dropout']),
        weight_decay=float(parameters['weight_decay']),batch=batch,microbatch=min(batch,8),length=128)
