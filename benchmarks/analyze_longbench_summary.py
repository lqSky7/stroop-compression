import os
import csv
from collections import defaultdict

models = [
    ("results/longbench/llama-3.1-8b/llama_longbench_results.csv", "Meta-Llama-3.1-8B-Instruct"),
    ("results/longbench/qwen2.5-7b/longbench_benchmark_results.csv", "Qwen2.5-7B-Instruct"),
    ("results/longbench/mistral-7b/mistral_longbench_results.csv", "Mistral-7B-Instruct-v0.3"),
    ("results/longbench/gemma-2-9b/gemma_longbench_results.csv", "Gemma-2-9B-It"),
]

for path, name in models:
    if not os.path.exists(path):
        # try checking relative to script location
        script_dir = os.path.dirname(os.path.abspath(__file__))
        alt_path = os.path.join(script_dir, "..", path)
        if os.path.exists(alt_path):
            path = alt_path
        else:
            continue
    print(f"\n{'='*25} {name} {'='*25}")
    rows = []
    with open(path, "r") as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append(r)
    
    by_config = defaultdict(lambda: defaultdict(list))
    for r in rows:
        cfg = r["method"]
        by_config[cfg]["turn1_f1"].append(float(r["turn1_f1"]))
        by_config[cfg]["turn2_f1"].append(float(r["turn2_goal_shift_f1"]))
        by_config[cfg]["overall_f1"].append(float(r["overall_f1"]))
        by_config[cfg]["overall_em"].append(float(r["overall_em"]))
        by_config[cfg]["speed"].append(float(r["decode_tokens_per_sec"]))
        by_config[cfg]["paging"].append(float(r["paging_time_ms"]))
        by_config[cfg]["eff_mb"].append(float(r["effective_kv_mb"]))
        by_config[cfg]["back_mb"].append(float(r["backing_store_mb"]))
        by_config[cfg]["bw_comp"].append(float(r["active_bandwidth_compression"]))
        by_config[cfg]["st_comp"].append(float(r["storage_compression"]))
    
    print(f"{'Method':<32} | {'T1 F1':<7} | {'T2 F1':<7} | {'Ovr F1':<7} | {'Ovr EM':<7} | {'Speed(t/s)':<10} | {'Paging':<8} | {'Act MB':<8} | {'Back MB':<8} | {'BW Comp':<7} | {'Store Comp':<7}")
    print("-" * 135)
    for cfg in sorted(by_config.keys()):
        d = by_config[cfg]
        t1 = sum(d["turn1_f1"])/len(d["turn1_f1"]) * 100
        t2 = sum(d["turn2_f1"])/len(d["turn2_f1"]) * 100
        ovr = sum(d["overall_f1"])/len(d["overall_f1"]) * 100
        em = sum(d["overall_em"])/len(d["overall_em"]) * 100
        spd = sum(d["speed"])/len(d["speed"])
        pag = sum(d["paging"])/len(d["paging"])
        eff = sum(d["eff_mb"])/len(d["eff_mb"])
        bck = sum(d["back_mb"])/len(d["back_mb"])
        bwc = sum(d["bw_comp"])/len(d["bw_comp"])
        stc = sum(d["st_comp"])/len(d["st_comp"])
        print(f"{cfg:<32} | {t1:>5.1f}% | {t2:>5.1f}% | {ovr:>5.1f}% | {em:>5.1f}% | {spd:>9.2f} | {pag:>6.2f}ms | {eff:>6.1f}MB | {bck:>6.1f}MB | {bwc:>5.2f}x | {stc:>5.2f}x")

    print(f"\nTask Breakdown for {name}:")
    by_task_cfg = defaultdict(lambda: defaultdict(list))
    for r in rows:
        cfg = r["method"]
        task = r["task_name"]
        by_task_cfg[(cfg, task)]["t1"].append(float(r["turn1_f1"]))
        by_task_cfg[(cfg, task)]["t2"].append(float(r["turn2_goal_shift_f1"]))
        by_task_cfg[(cfg, task)]["ovr"].append(float(r["overall_f1"]))
    
    for task in ["hotpotqa_e", "2wikimqa_e", "qasper_e", "lcc_e"]:
        print(f"\n-- Task: {task} --")
        print(f"{'Method':<32} | {'T1 F1':<7} | {'T2 F1':<7} | {'Ovr F1':<7}")
        for cfg in ["0_full_kv_baseline", "1_kv_quant_4bit", "3_snap_h2o_evict", "5_question_aware_block", "8_kivi4bit_paged_block_s1_s2"]:
            if (cfg, task) in by_task_cfg:
                d = by_task_cfg[(cfg, task)]
                t1 = sum(d["t1"])/len(d["t1"]) * 100
                t2 = sum(d["t2"])/len(d["t2"]) * 100
                ovr = sum(d["ovr"])/len(d["ovr"]) * 100
                print(f"{cfg:<32} | {t1:>5.1f}% | {t2:>5.1f}% | {ovr:>5.1f}%")
