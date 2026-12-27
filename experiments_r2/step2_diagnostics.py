"""Step 2: Deterministic statistical and K-Paths diagnostics on frozen R1 caches.
Addresses Reviewer 3 Sections 2.1, 2.2, 2.3, 2.7, 2.10, 2.11 and Reviewer 1 Comment 2.
"""
from pathlib import Path
import json, collections
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
V3 = ROOT / 'experiments_v3'
OUT = Path(__file__).resolve().parent / 'results'
OUT.mkdir(parents=True, exist_ok=True)

items = json.loads((V3 / 'work/full_items.json').read_text(encoding='utf-8'))
g = json.loads((V3 / 'work/graph.json').read_text(encoding='utf-8'))
dnames = json.loads((ROOT / 'data/processed/disease_names.json').read_text(encoding='utf-8'))
drnames = json.loads((ROOT / 'data/processed/drug_names.json').read_text(encoding='utf-8'))

keys = np.array(sorted(items))
y = np.array([items[k]['label'] for k in keys])
ds = np.array([items[k]['disease'] for k in keys])
diseases = g['diseases']
groups = {d: np.flatnonzero(ds == d) for d in diseases}
covered = np.array([bool(items[k]['paths']) for k in keys])

deepdict = json.loads((V3 / 'work/full_deepseek_combined.json').read_text(encoding='utf-8'))
deep = np.array([deepdict[k]['score'] for k in keys])
cache = V3 / 'work/base_cache'

def pct(v):
    return (rankdata(v, method='average') - 0.5) / len(v)

def metric(idx, s):
    yy = y[idx]
    pos = np.flatnonzero(yy)
    un = np.flatnonzero(yy == 0)
    if not len(pos) or not len(un):
        return {'AP': float('nan'), 'AUROC': float('nan'), 'MRR': float('nan'), 'Recall10': float('nan')}
    ranks = [1 + np.sum((s[un] > s[p]) | ((s[un] == s[p]) & (keys[idx[un]] < keys[idx[p]]))) for p in pos]
    top = np.lexsort((keys[idx], -s))[:10]
    return {
        'AP': float(average_precision_score(yy, s)),
        'AUROC': float(roc_auc_score(yy, s)),
        'MRR': float(np.mean(1.0 / np.array(ranks))),
        'Recall10': float(yy[top].sum() / yy.sum()),
    }

def fuse_param(r, sp, tau=4.0, beta=1.0):
    n = len(r)
    a = -np.log(np.maximum(1.0 - r[sp], 1.0 / (2.0 * n))).mean(axis=0)
    if beta == 0.0:
        w = np.ones(r.shape[1], dtype=float) / r.shape[1]
    else:
        logits = beta * (a - a.max())
        w = np.exp(logits)
        w /= w.sum()
    if tau == 0.0:
        scores = r @ w
    else:
        scores = np.exp(tau * (r - 1.0)) @ w
    return scores, w, a

# Load base expert percentiles per disease
disease_ranks = {}
disease_bases = {}
for d in diseases:
    ix = groups[d]
    z = np.load(cache / (d.split(':')[-1] + '.npz'))
    assert list(z['keys']) == list(keys[ix])
    base = np.column_stack([z['qwen'], z['tfidf'], deep[ix]])
    ranks = np.column_stack([pct(base[:, j]) for j in range(3)])
    disease_bases[d] = base
    disease_ranks[d] = ranks

# 1. R3 §2.1: 2D Grid Sensitivity for upper-tail temperature (tau) and softmax scale (beta)
taus = [1.0, 2.0, 4.0, 8.0, 16.0]
betas = [0.0, 0.5, 1.0, 2.0, 4.0]
grid_rows = []
for tau in taus:
    for beta in betas:
        per_d_3 = []
        per_d_30 = []
        entropies = []
        max_ws = []
        t1d_ap30 = []
        other5_ap30 = []
        for d in diseases:
            ix = groups[d]
            r = disease_ranks[d]
            d_metrics = []
            for seed in range(100, 130):
                rng = np.random.default_rng(seed)
                sp = rng.choice(np.flatnonzero(y[ix]), 3, replace=False)
                sn = rng.choice(np.flatnonzero(y[ix] == 0), 3, replace=False)
                q = np.array(sorted(set(range(len(ix))) - set(sp) - set(sn)))
                s, w, _ = fuse_param(r, sp, tau=tau, beta=beta)
                m = metric(ix[q], s[q])
                d_metrics.append((seed, m))
                ent = float(-np.sum(w * np.log(np.clip(w, 1e-12, 1.0))) / np.log(3.0))
                entropies.append(ent)
                max_ws.append(float(w.max()))
            ap3 = np.mean([m['AP'] for sd, m in d_metrics if sd <= 102])
            ap30 = np.mean([m['AP'] for _, m in d_metrics])
            mrr30 = np.mean([m['MRR'] for _, m in d_metrics])
            rec30 = np.mean([m['Recall10'] for _, m in d_metrics])
            auroc30 = np.mean([m['AUROC'] for _, m in d_metrics])
            per_d_3.append(ap3)
            per_d_30.append((ap30, auroc30, mrr30, rec30))
            if d == 'Disease::MONDO:0005147':
                t1d_ap30.append(ap30)
            else:
                other5_ap30.append(ap30)
        arr30 = np.array(per_d_30)
        grid_rows.append({
            'tau': tau,
            'beta': beta,
            'AP_3seed': float(np.mean(per_d_3)),
            'AP_30seed': float(arr30[:, 0].mean()),
            'AUROC_30seed': float(arr30[:, 1].mean()),
            'MRR_30seed': float(arr30[:, 2].mean()),
            'Recall10_30seed': float(arr30[:, 3].mean()),
            'T1D_AP_30seed': float(np.mean(t1d_ap30)),
            'Excl_T1D_AP_30seed': float(np.mean(other5_ap30)),
            'mean_norm_entropy': float(np.mean(entropies)),
            'mean_max_weight': float(np.mean(max_ws)),
        })
pd.DataFrame(grid_rows).to_csv(OUT / 'tau_beta_grid.csv', index=False)

# 2. R3 §2.2: 30-draw Weight Dispersion & Support Draw Analysis
fw = pd.read_csv(V3 / 'results/fusion_weights.csv')
splits = json.loads((V3 / 'results/support_splits.json').read_text(encoding='utf-8'))
all_m = pd.read_csv(V3 / 'results/all_metrics.csv')
pscef_all = all_m[(all_m.method == 'PSCEF') & (all_m.subset == 'All drugs')].set_index(['disease', 'seed'])
rrf_all = all_m[(all_m.method == 'RRF (same three experts)') & (all_m.subset == 'All drugs')].set_index(['disease', 'seed'])

disp_rows = []
for d in diseases:
    g_fw = fw[fw.disease == d]
    row = {'disease': d, 'disease_name': dnames[d]}
    for col in ['Qwen', 'TF-IDF', 'DeepSeek']:
        v = g_fw[col].to_numpy()
        q25, q50, q75 = np.quantile(v, [0.25, 0.50, 0.75])
        row[f'{col}_mean'] = float(v.mean())
        row[f'{col}_sd'] = float(v.std(ddof=1))
        row[f'{col}_median'] = float(q50)
        row[f'{col}_iqr'] = float(q75 - q25)
        row[f'{col}_min'] = float(v.min())
        row[f'{col}_max'] = float(v.max())
        row[f'{col}_dom70_count'] = int(np.sum(v > 0.70))
        row[f'{col}_dom50_count'] = int(np.sum(v > 0.50))
    ap_p = np.array([pscef_all.loc[(d, s), 'AP'] for s in range(100, 130)])
    ap_r = np.array([rrf_all.loc[(d, s), 'AP'] for s in range(100, 130)])
    row['PSCEF_AP_30mean'] = float(ap_p.mean())
    row['PSCEF_AP_30sd'] = float(ap_p.std(ddof=1))
    row['RRF_AP_30mean'] = float(ap_r.mean())
    row['RRF_AP_30sd'] = float(ap_r.std(ddof=1))
    row['PSCEF_beats_RRF_draws'] = int(np.sum(ap_p > ap_r))
    disp_rows.append(row)
pd.DataFrame(disp_rows).to_csv(OUT / 'weight_dispersion_30draws.csv', index=False)

# T1D ramipril support draw check
t1d_draws = []
for sp_rec in splits:
    if sp_rec['disease'] != 'Disease::MONDO:0005147':
        continue
    sd = sp_rec['seed']
    pos_drugs = [k.split('|||')[0] for k in sp_rec['positive_support']]
    has_ramipril = 'DrugBank::DB00178' in pos_drugs
    w_row = fw[(fw.disease == 'Disease::MONDO:0005147') & (fw.seed == sd)].iloc[0]
    t1d_draws.append({
        'seed': sd,
        'has_ramipril': has_ramipril,
        'support_names': '; '.join(drnames.get(dr, dr) for dr in pos_drugs),
        'w_Qwen': float(w_row['Qwen']),
        'w_TFIDF': float(w_row['TF-IDF']),
        'w_DeepSeek': float(w_row['DeepSeek']),
        'PSCEF_AP': float(pscef_all.loc[('Disease::MONDO:0005147', sd), 'AP']),
        'RRF_AP': float(rrf_all.loc[('Disease::MONDO:0005147', sd), 'AP']),
    })
t1d_df = pd.DataFrame(t1d_draws)
t1d_df.to_csv(OUT / 't1d_support_composition_30draws.csv', index=False)

# 3. R3 §2.3: Leave-One-Disease-Out (LODO) Influence Table (both 3-seed and 30-seed)
bd3 = pd.read_csv(V3 / 'results/primary_by_disease.csv').pivot(index='disease', columns='method', values='AP')
bd30 = all_m[all_m.subset == 'All drugs'].groupby(['disease', 'method'])['AP'].mean().unstack('method')
lodo_rows = []
for label_drop, drop_d in [('None (All 6 diseases)', None)] + [(f'Exclude {dnames[d]}', d) for d in diseases]:
    sub3 = bd3 if drop_d is None else bd3.drop(index=drop_d)
    sub30 = bd30 if drop_d is None else bd30.drop(index=drop_d)
    lodo_rows.append({
        'setting': label_drop,
        'excluded_disease': drop_d or 'None',
        'n_diseases': len(sub3),
        'PSCEF_AP_3seed': float(sub3['PSCEF'].mean()),
        'RRF_AP_3seed': float(sub3['RRF (same three experts)'].mean()),
        'Diff_PSCEF_minus_RRF_3seed': float((sub3['PSCEF'] - sub3['RRF (same three experts)']).mean()),
        'Equal_AP_3seed': float(sub3['Equal evidence fusion'].mean()),
        'QwenLR_AP_3seed': float(sub3['Qwen literal LR'].mean()),
        'PSCEF_AP_30seed': float(sub30['PSCEF'].mean()),
        'RRF_AP_30seed': float(sub30['RRF (same three experts)'].mean()),
        'Diff_PSCEF_minus_RRF_30seed': float((sub30['PSCEF'] - sub30['RRF (same three experts)']).mean()),
    })
pd.DataFrame(lodo_rows).to_csv(OUT / 'lodo_influence.csv', index=False)

# 4. R3 §2.7: Exact K-Paths connected vs fallback path distribution
kp = json.loads((V3 / 'work/kpaths_items.json').read_text(encoding='utf-8'))
kp_rows = []
for scope_label, filter_fn in [('All 6 diseases (26,862 pairs)', lambda k, x: True),
                               ('Mapped positives (144 pairs)', lambda k, x: items[k]['label'] == 1),
                               ('Unlabelled pairs (26,718 pairs)', lambda k, x: items[k]['label'] == 0)] + [
                               (dnames[d], lambda k, x, dd=d: items[k]['disease'] == dd) for d in diseases]:
    cnt = collections.Counter()
    total = 0
    for k, v in kp.items():
        if not filter_fn(k, v):
            continue
        total += 1
        ps = v['paths']
        c2 = sum(1 for p in ps if len(p) == 2)
        c3 = sum(1 for p in ps if len(p) == 3)
        fb = sum(1 for p in ps if len(p) == 1)
        if c2 == 0 and c3 == 0 and fb == 0:
            cat = '0_paths_connected_gt3hops'
        elif fb > 0:
            cat = f'fallback_disconnected_{fb}_neighbors'
        elif c2 == 1 and c3 == 0:
            cat = 'connected_2hop_only (1 path)'
        elif c2 == 0 and c3 == 1:
            cat = 'connected_3hop_only (1 path)'
        elif c2 == 1 and c3 == 1:
            cat = 'connected_both_2hop_and_3hop (2 paths)'
        else:
            cat = f'other_{c2}_{c3}_{fb}'
        cnt[cat] += 1
    kp_rows.append({
        'scope': scope_label,
        'total_pairs': total,
        'connected_2_paths': cnt['connected_both_2hop_and_3hop (2 paths)'],
        'connected_1_path_2hop': cnt['connected_2hop_only (1 path)'],
        'connected_1_path_3hop': cnt['connected_3hop_only (1 path)'],
        'fallback_1_neighbor': cnt['fallback_disconnected_1_neighbors'],
        'fallback_2_neighbors': cnt['fallback_disconnected_2_neighbors'],
        'zero_paths': cnt['0_paths_connected_gt3hops'],
        'gt2_paths': sum(v for k2, v in cnt.items() if k2.startswith('other_')),
    })
pd.DataFrame(kp_rows).to_csv(OUT / 'kpaths_path_distribution.csv', index=False)

# 5. R3 §2.10 & §2.11: Support-budget query denominators & Post-support strata finite-sample permutation chance AP
denom_rows = []
for d in diseases:
    p_tot = int(y[groups[d]].sum())
    denom_rows.append({
        'disease': d,
        'disease_name': dnames[d],
        'total_candidates': 4477,
        'P_d_total': p_tot,
        'query_candidates_k1': 4475,
        'query_positives_k1': p_tot - 1,
        'query_candidates_k3': 4471,
        'query_positives_k3': p_tot - 3,
        'query_candidates_k5': 4467,
        'query_positives_k5': p_tot - 5,
    })
pd.DataFrame(denom_rows).to_csv(OUT / 'support_budget_denominators.csv', index=False)

# Finite-sample permutation chance-level AP for each stratum across 30 support draws
rng_perm = np.random.default_rng(20261227)
strata_rows = []
for subset in ['All drugs', 'Path-covered', 'No two-edge path']:
    for d in diseases:
        ix = groups[d]
        n_qs, n_ps, prevs, perm_aps, pscef_aps, rrf_aps = [], [], [], [], [], []
        valid_draws = 0
        for seed in range(100, 130):
            rng = np.random.default_rng(seed)
            sp = rng.choice(np.flatnonzero(y[ix]), 3, replace=False)
            sn = rng.choice(np.flatnonzero(y[ix] == 0), 3, replace=False)
            q = np.array(sorted(set(range(len(ix))) - set(sp) - set(sn)))
            qi = q if subset == 'All drugs' else q[covered[ix[q]]] if subset == 'Path-covered' else q[~covered[ix[q]]]
            yy = y[ix[qi]]
            nq = len(yy)
            np_pos = int(yy.sum())
            n_qs.append(nq)
            n_ps.append(np_pos)
            if np_pos > 0 and np_pos < nq:
                valid_draws += 1
                prevs.append(np_pos / nq)
                # 200 random permutations per seed (30 * 200 = 6,000 permutations per disease-stratum!)
                p_scores = [average_precision_score(yy, rng_perm.random(nq)) for _ in range(200)]
                perm_aps.append(float(np.mean(p_scores)))
                sub_m = all_m[(all_m.disease == d) & (all_m.seed == seed) & (all_m.subset == subset)]
                pscef_aps.append(float(sub_m[sub_m.method == 'PSCEF']['AP'].iloc[0]))
                rrf_aps.append(float(sub_m[sub_m.method == 'RRF (same three experts)']['AP'].iloc[0]))
        mean_chance = float(np.mean(perm_aps)) if perm_aps else float('nan')
        mean_pscef = float(np.mean(pscef_aps)) if pscef_aps else float('nan')
        mean_rrf = float(np.mean(rrf_aps)) if rrf_aps else float('nan')
        strata_rows.append({
            'subset': subset,
            'disease': d,
            'disease_name': dnames[d],
            'valid_draws_of_30': valid_draws,
            'n_query_mean': float(np.mean(n_qs)),
            'n_query_range': f'{min(n_qs)}-{max(n_qs)}',
            'n_positive_mean': float(np.mean(n_ps)),
            'n_positive_range': f'{min(n_ps)}-{max(n_ps)}',
            'prevalence_pct_mean': float(100.0 * np.mean(prevs)) if prevs else 0.0,
            'chance_AP_perm_mean': mean_chance,
            'PSCEF_AP_30mean': mean_pscef,
            'RRF_AP_30mean': mean_rrf,
            'PSCEF_lift_over_chance': float(mean_pscef / mean_chance) if mean_chance > 0 else float('nan'),
        })
strata_df = pd.DataFrame(strata_rows)
strata_df.to_csv(OUT / 'strata_prevalence_and_chance_ap.csv', index=False)

print('=== TAU x BETA GRID (AP_30seed) ===')
print(pd.DataFrame(grid_rows).pivot(index='tau', columns='beta', values='AP_30seed').round(3).to_string())
print('\n=== T1D RAMIPRIL vs NON-RAMIPRIL SUPPORTS (30 draws) ===')
print(t1d_df.groupby('has_ramipril')[['w_DeepSeek', 'PSCEF_AP', 'RRF_AP']].agg(['count', 'mean', 'std']).round(3).to_string())
print('\n=== LODO INFLUENCE (3-seed & 30-seed) ===')
print(pd.DataFrame(lodo_rows)[['setting', 'PSCEF_AP_3seed', 'RRF_AP_3seed', 'Diff_PSCEF_minus_RRF_3seed', 'PSCEF_AP_30seed', 'RRF_AP_30seed', 'Diff_PSCEF_minus_RRF_30seed']].round(3).to_string())
print('\n=== STRATA MACRO SUMMARY (30 draws) ===')
print(strata_df.groupby('subset')[['n_query_mean', 'n_positive_mean', 'prevalence_pct_mean', 'chance_AP_perm_mean', 'PSCEF_AP_30mean', 'RRF_AP_30mean', 'PSCEF_lift_over_chance']].mean().round(4).to_string())
