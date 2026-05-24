import json
from pathlib import Path

models = {
    "LLaMA-2-7B": "lens_result_llama/sweep_results.json",
    "Mistral-7B-v0.1": "lens_result_mistral/sweep_results.json",
    "Qwen-2.5-7B": "lens_result_qwen2_5/sweep_results.json",
    "Yi-1.5-9B": "lens_result_yi_1_5/sweep_results.json"
}

def format_table(model_name, filepath):
    with open(filepath) as f:
        data = json.load(f)
    
    baseline = data.get('baseline')
    has_tl = baseline.get('tl_lpcp') is not None
    
    # Header columns
    cols = ["Method", "Sparsity", "PPL", "HS", "PIQA", "ARC"]
    cols.append("dLPCP [min, max]")
    cols.append("dTRS [min, max]")
    cols.append("dRRD [min, max]")
    if has_tl:
        cols.append("dTL_LPCP [min, max]")
        cols.append("dTL_TRS [min, max]")
        
    lines = []

    
    header_str = " | ".join(cols)
    lines.append(f"| {header_str} |")
    # format alignment: left for first two columns, right for the rest
    sep_str = " | ".join([":---" if i < 2 else "---:" for i in range(len(cols))])
    lines.append(f"| {sep_str} |")
    
    # Sort keys: baseline first, then random, magnitude, wanda, sparsegpt, heads, nirvana, flap, by sparsity
    methods_order = ['baseline', 'random', 'magnitude', 'wanda', 'sparsegpt', 'heads', 'nirvana', 'flap']
    
    def get_sort_key(k):
        if k == 'baseline':
            return (0, 0)
        res = data[k]
        method = res.get('method', k)
        sparsity = res.get('target_sparsity', 0.0)
        try:
            m_idx = methods_order.index(method)
        except ValueError:
            m_idx = len(methods_order)
        return (m_idx + 1, sparsity)
        
    sorted_keys = [k for k in sorted(data.keys(), key=get_sort_key) if data[k].get('method', k) != 'heads' and not k.startswith('heads')]
    
    for key in sorted_keys:
        res = data[key]
        
        # Get downstream accuracy values
        def get_acc_str(acc_key):
            val = res.get(acc_key)
            if val is None:
                return "--"
            if isinstance(val, float):
                return f"{val*100:.1f}%"
            return str(val)
            
        hs_str = get_acc_str('hellaswag_acc')
        piqa_str = get_acc_str('piqa_acc')
        arc_str = get_acc_str('arc_easy_acc')
        
        if key == 'baseline':
            row = ["baseline", "0%", f"{res['ppl']:.2f}", hs_str, piqa_str, arc_str]
            row.append("--")
            row.append("--")
            row.append("--")
            if has_tl:
                row.append("--")
                row.append("--")
            lines.append(f"| {' | '.join(row)} |")
            continue
            
        m = res.get('method', key)
        s = f"{res.get('target_sparsity', 0.0)*100:.0f}%"
        ppl_val = f"{res['ppl']:.2f}"
        
        # Calculate dLPCP and range of LPCP
        def get_stat_str(delta_key, actual_key, is_int=False, float_fmt=".2f"):
            if delta_key not in res or actual_key not in res:
                return "--"
            deltas = res[delta_key]
            actuals = res[actual_key]
            if isinstance(deltas, list):
                d_max = max(deltas) if delta_key != 'delta_rrd' else min(deltas)
            else:
                d_max = deltas
            
            if isinstance(actuals, list) and len(actuals) > 0:
                act_min = min(actuals)
                act_max = max(actuals)
            else:
                act_min = actuals
                act_max = actuals
                
            if is_int:
                return f"{d_max:+.0f} [{act_min:.0f}, {act_max:.0f}]"
            else:
                return f"{d_max:+{float_fmt}} [{act_min:{float_fmt}}, {act_max:{float_fmt}}]"
                
        dlpcp_str = get_stat_str('delta_lpcp', 'lpcp', is_int=False)
        dtrs_str = get_stat_str('delta_trs', 'trs', is_int=True)
        drrd_str = get_stat_str('delta_rrd', 'rrd', is_int=False, float_fmt=".1f")
        
        row = [m, s, ppl_val, hs_str, piqa_str, arc_str, dlpcp_str, dtrs_str, drrd_str]
        
        if has_tl:
            dtl_lpcp_str = get_stat_str('delta_tl_lpcp', 'tl_lpcp', is_int=False)
            dtl_trs_str = get_stat_str('delta_tl_trs', 'tl_trs', is_int=True)
            row.append(dtl_lpcp_str)
            row.append(dtl_trs_str)
            
        lines.append(f"| {' | '.join(row)} |")
        
    return "\n".join(lines)

if __name__ == "__main__":
    for name, path in models.items():
        print(f"==================== {name} ====================")
        print(format_table(name, path))
        print("\n")
