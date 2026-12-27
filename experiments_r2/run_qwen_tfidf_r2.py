"""Evaluate all Qwen + TF-IDF models and retrieval robustness variants across:
1. R3 §2.5: Path-retrieval heuristic sensitivity (default costs vs uniform hub-penalized vs max_paths=1 vs max_paths=5).
2. R1 #4 & R3 §2.9: Input controls (Full evidence vs Static-DRKG-only vs Graph-evidence removed vs Bare names-only).
3. WP1: External 7 uninspected rare/specialty autoimmune diseases (source=frozen 6 main diseases, target=7 external diseases).
When DeepSeek R2 scores (r2_deepseek_scores.json) are available, also computes full 3-expert PSCEF, RRF, and Equal Fusion!
"""
from pathlib import Path
import sys, json, hashlib
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.preprocessing import normalize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
V3 = ROOT / 'experiments_v3'
R2 = Path(__file__).resolve().parent
WORK = R2 / 'work'
OUT = R2 / 'results'
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / 'experiments_v2'))
from gpu_logistic import gpu_fit_predict

dnames = json.loads((ROOT / 'data/processed/disease_names.json').read_text(encoding='utf-8'))
v3_items = json.loads((V3 / 'work/full_items.json').read_text(encoding='utf-8'))
v3_keys = np.array(sorted(v3_items))
z_v3 = np.load(V3 / 'work/full_embeddings.npz')
assert list(z_v3['keys']) == list(v3_keys)
v3_embs = z_v3['embedding']
del z_v3

# Map text -> embedding (from v3 cache + SiliconFlow r2_new_embeddings.npz)
text_to_v3idx = {}
for idx, k in enumerate(v3_keys):
    text_to_v3idx.setdefault(v3_items[k]['text'], idx)

z_r2 = np.load(WORK / 'r2_new_embeddings.npz')
r2_id_to_idx = {str(tid): i for i, tid in enumerate(z_r2['ids'])}
r2_embs = z_r2['embedding']
del z_r2

def get_embeddings_for_dataset(ds_dict, ordered_keys):
    mat = np.empty((len(ordered_keys), 4096), dtype='float32')
    for i, k in enumerate(ordered_keys):
        t = ds_dict[k]['text']
        if t in text_to_v3idx:
            mat[i] = v3_embs[text_to_v3idx[t]]
        else:
            tid = hashlib.sha256(t.encode('utf-8')).hexdigest()[:20]
            mat[i] = r2_embs[r2_id_to_idx[tid]]
    return normalize(mat).astype('float32')

# Optional DeepSeek lookup (v3 cache + r2_deepseek_scores.json if present)
v3_deep = json.loads((V3 / 'work/full_deepseek_combined.json').read_text(encoding='utf-8'))
text_to_deep = {}
for k, rec in v3_items.items():
    text_to_deep.setdefault(rec['text'], float(rec['score']) if 'score' in rec else float(v3_deep[k]['score']))

r2_deep_path = WORK / 'r2_deepseek_scores.json'
r2_deep = json.loads(r2_deep_path.read_text(encoding='utf-8')) if r2_deep_path.exists() else {}

def get_deepseek_for_dataset(ds_dict, ordered_keys):
    scores = np.empty(len(ordered_keys), dtype=float)
    for i, k in enumerate(ordered_keys):
        t = ds_dict[k]['text']
        if t in text_to_deep:
            scores[i] = text_to_deep[t]
        else:
            tid = hashlib.sha256(t.encode('utf-8')).hexdigest()[:20]
            if tid not in r2_deep:
                return None
            scores[i] = float(r2_deep[tid]['score'])
    return scores

def pct(v):
    return (rankdata(v, method='average') - 0.5) / len(v)

def metric(keys_arr, y_arr, idx, s):
    yy = y_arr[idx]
    pos = np.flatnonzero(yy)
    un = np.flatnonzero(yy == 0)
    if not len(pos) or not len(un):
        return {'AP': float('nan'), 'AUROC': float('nan'), 'MRR': float('nan'), 'Recall10': float('nan')}
    ranks = [1 + np.sum((s[un] > s[p]) | ((s[un] == s[p]) & (keys_arr[idx[un]] < keys_arr[idx[p]]))) for p in pos]
    top = np.lexsort((keys_arr[idx], -s))[:10]
    return {
        'AP': float(average_precision_score(yy, s)),
        'AUROC': float(roc_auc_score(yy, s)),
        'MRR': float(np.mean(1.0 / np.array(ranks))),
        'Recall10': float(yy[top].sum() / yy.sum()),
    }

def fuse(r, sp, cols=None, equal=False):
    ex = np.arange(r.shape[1]) if cols is None else np.array(cols)
    a = -np.log(np.maximum(1.0 - r[sp][:, ex], 1.0 / (2.0 * len(r)))).mean(axis=0)
    w = np.ones(len(ex)) / len(ex) if equal else np.exp(a - a.max()) / np.exp(a - a.max()).sum()
    return np.exp(4.0 * (r[:, ex] - 1.0)) @ w, w

# Part 1 & 2: Main-6 Variants (R3 §2.5 Retrieval Sensitivity + R1 #4 Prior-Knowledge/Graph Controls)
main6_variants = {
    'Full literal evidence (default)': v3_items,
    'Static DRKG only (no GLM edges)': json.loads((WORK / 'main6_static_drkg.json').read_text(encoding='utf-8')),
    'Uniform cost + hub-degree penalty': json.loads((WORK / 'main6_hub_penalized.json').read_text(encoding='utf-8')),
    'Path budget: max 1 path': json.loads((WORK / 'main6_budget_1path.json').read_text(encoding='utf-8')),
    'Path budget: max 5 paths': json.loads((WORK / 'main6_budget_5paths.json').read_text(encoding='utf-8')),
    'Graph-evidence removed (no-path template)': json.loads((WORK / 'main6_graph_removed.json').read_text(encoding='utf-8')),
    'Names-only (bare entity names)': json.loads((WORK / 'main6_bare_names.json').read_text(encoding='utf-8')),
}

main6_diseases = sorted({x['disease'] for x in v3_items.values()})
ablation_rows = []
for v_name, ds_dict in main6_variants.items():
    ks = np.array(sorted(ds_dict))
    yv = np.array([ds_dict[k]['label'] for k in ks])
    dsv = np.array([ds_dict[k]['disease'] for k in ks])
    X = get_embeddings_for_dataset(ds_dict, ks)
    deep_v = get_deepseek_for_dataset(ds_dict, ks)
    # Note: for retrieval variants where DeepSeek isn't re-scored (hub_penalized, budget_1path, budget_5paths),
    # we evaluate Qwen literal LR, TF-IDF LR, and 2-expert PSCEF(Qwen+TF-IDF); when deep_v exists, full 3-expert PSCEF & RRF!
    # Also for names-only, if graph_removed DeepSeek scores exist, bare_names shares zero-graph status.
    if deep_v is None and v_name == 'Names-only (bare entity names)':
        deep_v = get_deepseek_for_dataset(main6_variants['Graph-evidence removed (no-path template)'], ks)
    for d in main6_diseases:
        tr = np.flatnonzero(dsv != d)
        ix = np.flatnonzero(dsv == d)
        vec = TfidfVectorizer(token_pattern=r'(?u)\b[\w:]+\b', ngram_range=(1, 2), max_features=15000)
        tf = vec.fit_transform([ds_dict[k]['text'] for k in ks[tr]])
        tq = vec.transform([ds_dict[k]['text'] for k in ks[ix]])
        lr = LogisticRegression(C=1, class_weight='balanced', max_iter=1000, solver='liblinear')
        lr.fit(tf, yv[tr])
        tfs = lr.decision_function(tq)
        qws = gpu_fit_predict(X[tr], yv[tr], X[ix], cs=(1,))[:, 0]
        r2 = np.column_stack([pct(qws), pct(tfs)])
        r3 = np.column_stack([pct(qws), pct(tfs), pct(deep_v[ix])]) if deep_v is not None else None
        for seed in range(100, 130):
            rng = np.random.default_rng(seed)
            sp = rng.choice(np.flatnonzero(yv[ix]), 3, replace=False)
            sn = rng.choice(np.flatnonzero(yv[ix] == 0), 3, replace=False)
            q = np.array(sorted(set(range(len(ix))) - set(sp) - set(sn)))
            methods = {
                'Qwen literal LR': qws,
                'TF-IDF LR': tfs,
                'PSCEF (Qwen + TF-IDF)': fuse(r2, sp)[0],
            }
            if r3 is not None:
                methods['DeepSeek'] = deep_v[ix]
                methods['PSCEF (3 experts)'] = fuse(r3, sp)[0]
                methods['RRF (3 experts)'] = np.sum(1.0 / (60.0 + len(ix) * (1.0 - r3) + 0.5), axis=1)
                methods['Equal fusion (3 experts)'] = fuse(r3, sp, equal=True)[0]
            for m_name, sc in methods.items():
                ablation_rows.append({
                    'variant': v_name,
                    'disease': d,
                    'disease_name': dnames[d],
                    'seed': seed,
                    'method': m_name,
                    **metric(ks, yv, ix[q], sc[q]),
                })
    print('Evaluated variant:', v_name, '| has_deepseek:', deep_v is not None, flush=True)

ab_df = pd.DataFrame(ablation_rows)
ab_df.to_csv(OUT / 'main6_input_and_retrieval_ablations_all.csv', index=False)
ab_sum = ab_df.groupby(['variant', 'method', 'disease'])[['AP', 'AUROC', 'MRR', 'Recall10']].mean().groupby(['variant', 'method']).mean().reset_index()
ab_sum.to_csv(OUT / 'main6_input_and_retrieval_ablations_summary.csv', index=False)

# Part 3: External 7 Uninspected Rare Autoimmune Diseases (Source = All 6 Main Diseases!)
ext_items = json.loads((WORK / 'external7_default.json').read_text(encoding='utf-8'))
ext_keys = np.array(sorted(ext_items))
y_ext = np.array([ext_items[k]['label'] for k in ext_keys])
ds_ext = np.array([ext_items[k]['disease'] for k in ext_keys])
ext_diseases = sorted({x['disease'] for x in ext_items.values()})

X_src = normalize(v3_embs).astype('float32')
y_src = np.array([v3_items[k]['label'] for k in v3_keys])
X_ext = get_embeddings_for_dataset(ext_items, ext_keys)
deep_ext = get_deepseek_for_dataset(ext_items, ext_keys)

# Train frozen source-only TF-IDF LR and Qwen LR on ALL 6 development diseases (26,862 pairs, 144 positives)
vec_src = TfidfVectorizer(token_pattern=r'(?u)\b[\w:]+\b', ngram_range=(1, 2), max_features=15000)
tf_src = vec_src.fit_transform([v3_items[k]['text'] for k in v3_keys])
lr_src = LogisticRegression(C=1, class_weight='balanced', max_iter=1000, solver='liblinear')
lr_src.fit(tf_src, y_src)

# Indication frequency across the 6 source diseases (4,477 drugs)
drugs_sorted = sorted({v3_items[k]['drug'] for k in v3_keys})
src_pos_by_d = {d: {v3_items[k]['drug'] for k in v3_keys if v3_items[k]['disease'] == d and v3_items[k]['label'] == 1} for d in main6_diseases}
freq_6src = np.array([sum(int(dr in src_pos_by_d[d]) for d in main6_diseases) for dr in drugs_sorted], dtype=float)

ext_rows = []
ext_weight_rows = []
for d in ext_diseases:
    ix = np.flatnonzero(ds_ext == d)
    tq_ext = vec_src.transform([ext_items[k]['text'] for k in ext_keys[ix]])
    tfs = lr_src.decision_function(tq_ext)
    qws = gpu_fit_predict(X_src, y_src, X_ext[ix], cs=(1,))[:, 0]
    r2 = np.column_stack([pct(qws), pct(tfs)])
    r3 = np.column_stack([pct(qws), pct(tfs), pct(deep_ext[ix])]) if deep_ext is not None else None
    for seed in range(100, 130):
        rng = np.random.default_rng(seed)
        sp = rng.choice(np.flatnonzero(y_ext[ix]), 3, replace=False)
        sn = rng.choice(np.flatnonzero(y_ext[ix] == 0), 3, replace=False)
        q = np.array(sorted(set(range(len(ix))) - set(sp) - set(sn)))
        methods = {
            'Qwen literal LR': qws,
            'TF-IDF LR': tfs,
            'Indication frequency': freq_6src,
            'PSCEF without DeepSeek': fuse(r2, sp)[0],
        }
        if seed <= 102:
            # Also evaluate Qwen LR + 3 target positive & 3 unlabelled supports
            X_fit = np.vstack([X_src, X_ext[ix[sp]], X_ext[ix[sn]]])
            y_fit = np.r_[y_src, y_ext[ix[sp]], y_ext[ix[sn]]]
            methods['Qwen LR + supports'] = gpu_fit_predict(X_fit, y_fit, X_ext[ix], cs=(1,))[:, 0]
        if r3 is not None:
            ps_sc, w3 = fuse(r3, sp)
            ext_weight_rows.append({'disease': d, 'disease_name': dnames[d], 'seed': seed, 'Qwen': float(w3[0]), 'TF-IDF': float(w3[1]), 'DeepSeek': float(w3[2])})
            methods['DeepSeek'] = deep_ext[ix]
            methods['PSCEF'] = ps_sc
            methods['RRF (same three experts)'] = np.sum(1.0 / (60.0 + len(ix) * (1.0 - r3) + 0.5), axis=1)
            methods['Equal evidence fusion'] = fuse(r3, sp, equal=True)[0]
            a3 = -np.log(np.maximum(1.0 - r3[sp], 1.0 / (2.0 * len(r3)))).mean(axis=0)
            methods['Support-selected expert'] = np.column_stack([qws, tfs, deep_ext[ix]])[:, int(a3.argmax())]
        for m_name, sc in methods.items():
            ext_rows.append({
                'disease': d,
                'disease_name': dnames[d],
                'seed': seed,
                'method': m_name,
                'n_query': len(q),
                'n_positive': int(y_ext[ix[q]].sum()),
                **metric(ext_keys, y_ext, ix[q], sc[q]),
            })
    print('Evaluated external disease:', dnames[d], '| has_deepseek:', deep_ext is not None, flush=True)

ext_df = pd.DataFrame(ext_rows)
ext_df.to_csv(OUT / 'external7_all_metrics.csv', index=False)
if ext_weight_rows:
    pd.DataFrame(ext_weight_rows).to_csv(OUT / 'external7_fusion_weights.csv', index=False)
ext_sum = ext_df.groupby(['method', 'disease'])[['AP', 'AUROC', 'MRR', 'Recall10']].mean().groupby('method').mean().sort_values('AP', ascending=False)
ext_sum.to_csv(OUT / 'external7_summary_30draws.csv')
ext_by_d = ext_df.groupby(['disease_name', 'method'])[['AP', 'AUROC', 'MRR', 'Recall10']].mean().unstack('method')
ext_by_d.to_csv(OUT / 'external7_by_disease_30draws.csv')

print('\n=== MAIN-6 RETRIEVAL & INPUT ABLATION SUMMARY (30 DRAWS) ===')
print(ab_sum.pivot(index='variant', columns='method', values='AP').round(3).to_string())
print('\n=== EXTERNAL 7 DISEASES MACRO SUMMARY (30 DRAWS) ===')
print(ext_sum.round(3).to_string())
print('\n=== EXTERNAL 7 DISEASES AP BY DISEASE (30 DRAWS) ===')
print(ext_df.groupby(['disease_name', 'method'])['AP'].mean().unstack('method').round(3).to_string())
