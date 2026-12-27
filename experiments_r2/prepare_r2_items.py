"""Prepare all R2 experimental item sets with strict text deduplication against frozen R1 caches:
1. WP1 External validation cohort: 7 previously uninspected rare/specialty autoimmune diseases (31,339 pairs, 54 positives).
2. WP2 Main-6 prior-knowledge & graph controls (Reviewer 1 Comment 4 & Reviewer 3 §2.5, §2.9):
   - graph_removed (names + uniform no-path template on all 26,862 pairs; removes 100% of molecular graph evidence)
   - bare_names (minimal drug + disease identifier/name string on all 26,862 pairs)
   - static_drkg_only (removes all 36,584 glm-4-air literature-extracted edges)
   - uniform_hub_penalized (R3 §2.5: equal cost=1 across sources, sorted by ascending intermediate gene degree to penalize hubs)
   - budget_1path (R3 §2.5: max_paths=1)
   - budget_5paths (R3 §2.5: max_paths=5)
"""
from pathlib import Path
import json, csv, collections, hashlib

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / 'data/raw'
P = ROOT / 'data/processed'
V3 = ROOT / 'experiments_v3'
WORK = Path(__file__).resolve().parent / 'work'
WORK.mkdir(parents=True, exist_ok=True)

status = json.loads((D / 'drug_status_lookup.json').read_text(encoding='utf-8'))
approved = sorted(k for k, v in status.items() if v == 'approved')
approved_set = set(approved)
dnames = json.loads((P / 'disease_names.json').read_text(encoding='utf-8'))
drnames = json.loads((P / 'drug_names.json').read_text(encoding='utf-8'))

mapping = collections.defaultdict(set)
for r in json.loads((P / 'exact_disease_map.json').read_text(encoding='utf-8')):
    mapping[r['drkg_id']].add(r['mondo'])

labels = collections.defaultdict(set)
for r in json.loads((P / 'curated_labels.json').read_text(encoding='utf-8')):
    if r['drug'] in approved_set:
        labels[r['disease']].add(r['drug'])

main6 = sorted(json.loads((V3 / 'work/graph.json').read_text(encoding='utf-8'))['diseases'])
# Option A: All uninspected curated autoimmune/immunological diseases with >= 4 approved positives,
# excluding direct clinical subtypes of main6 (RRMS MONDO:0005314 -> subtype of MS; DLE MONDO:0019558 -> cutaneous subtype of lupus)
excluded_subtypes = {'Disease::MONDO:0005314', 'Disease::MONDO:0019558'}
external7 = sorted(
    d for d, pos in labels.items()
    if len(pos) >= 4 and d not in set(main6) and d not in excluded_subtypes
)
assert len(external7) == 7, f'Expected 7 external diseases, got {external7}'

# Build molecular edge tables (static DRKG vs augmented DRKG+GLM)
targets_static = collections.defaultdict(dict)
genes_static = collections.defaultdict(dict)
gene_degree = collections.Counter()

def add_edge(dic, key, g, tr, source, cost):
    item = {'triple': tr, 'source': source, 'cost': cost}
    if g not in dic[key] or (cost, str(tr)) < (dic[key][g]['cost'], str(dic[key][g]['triple'])):
        dic[key][g] = item

with open(D / 'drkg.tsv', encoding='utf-8') as f:
    for line in f:
        h, r, t = line.rstrip('\r\n').split('\t')
        drug = h.replace('Compound::', 'DrugBank::')
        if drug in approved_set and t.startswith('Gene::') and r in ['DRUGBANK::target::Compound:Gene', 'Hetionet::CbG::Compound:Gene']:
            add_edge(targets_static, drug, t, [h, r, t], 'DRKG', 1 if r.startswith('DRUGBANK') else 2)
            gene_degree[t] += 1
        if h in mapping and t.startswith('Gene::') and r == 'Hetionet::DaG::Disease:Gene':
            for dis in mapping[h]:
                add_edge(genes_static, dis, t, [h, r, t], 'DRKG', 1)
                gene_degree[t] += 1
        if t in mapping and h.startswith('Gene::') and r in ['GNBR::L::Gene:Disease', 'GNBR::G::Gene:Disease']:
            for dis in mapping[t]:
                add_edge(genes_static, dis, h, [h, r, t], 'GNBR', 3)
                gene_degree[h] += 1

targets_aug = collections.defaultdict(dict, {k: dict(v) for k, v in targets_static.items()})
genes_aug = collections.defaultdict(dict, {k: dict(v) for k, v in genes_static.items()})
with open(D / 'llm_extracted_labeled_triplets_glm4.csv', encoding='utf-8') as f:
    for x in csv.DictReader(f):
        h, r, t = x['head'], x['relation'], x['tail']
        if h in approved_set and t.startswith('Gene::') and r == 'interacts_with':
            add_edge(targets_aug, h, t, [h, r, t], 'GLM_unvalidated', 4)
            gene_degree[t] += 1
        if h.startswith('Gene::') and t in dnames and r == 'associated_with':
            add_edge(genes_aug, t, h, [h, r, t], 'GLM_unvalidated', 4)
            gene_degree[h] += 1
        if t.startswith('Gene::') and h in dnames and r == 'associated_with':
            add_edge(genes_aug, h, t, [h, r, t], 'GLM_unvalidated', 4)
            gene_degree[t] += 1

def format_no_path(drug, dis):
    return (
        f"Candidate {drug} ({drnames.get(drug, drug)}) and disease {dis} ({dnames[dis]}). "
        f"Graph evidence: No allowed two-edge molecular path was retrieved. "
        f"Absence of a path does not establish absence of a treatment association."
    )

def format_with_paths(drug, dis, pp):
    if not pp:
        return format_no_path(drug, dis)
    facts = []
    for p in pp:
        for e in p['edges']:
            fact = ' --'.join([e['triple'][0], e['triple'][1] + '--> ' + e['triple'][2]]) + ' [source: ' + e['source'] + ']'
            if fact not in facts:
                facts.append(fact)
    return (
        f"Candidate {drug} ({drnames.get(drug, drug)}) and disease {dis} ({dnames[dis]}). "
        f"Graph evidence: {'; '.join(facts)}. "
        f"These relationships do not establish clinical efficacy or causal direction beyond the recorded relation."
    )

def build_universe(disease_list, tt, gg, max_paths=3, mode='default'):
    out = {}
    for dis in disease_list:
        g_dis = gg.get(dis, {})
        pos_dis = labels[dis]
        for drug in approved:
            k = drug + '|||' + dis
            t_dr = tt.get(drug, {})
            common = set(t_dr) & set(g_dis)
            if mode == 'graph_removed' or not common:
                pp = []
                text = format_no_path(drug, dis)
            elif mode == 'bare_names':
                pp = []
                text = f"Candidate {drug} ({drnames.get(drug, drug)}) and disease {dis} ({dnames[dis]})."
            else:
                cand_paths = [
                    {
                        'gene': g,
                        'edges': [t_dr[g], g_dis[g]],
                        'cost': t_dr[g]['cost'] + g_dis[g]['cost'],
                        'degree': gene_degree[g],
                    }
                    for g in common
                ]
                if mode == 'uniform_hub_penalized':
                    # Uniform edge cost = 1 + 1 = 2; rank by ascending intermediate gene degree, then gene ID
                    pp = sorted(cand_paths, key=lambda z: (z['degree'], z['gene']))[:max_paths]
                else:
                    pp = sorted(cand_paths, key=lambda z: (z['cost'], z['gene']))[:max_paths]
                text = format_with_paths(drug, dis, pp)
            if mode == 'bare_names':
                text = f"Candidate {drug} ({drnames.get(drug, drug)}) and disease {dis} ({dnames[dis]})."
                pp = []
            out[k] = {
                'drug': drug,
                'disease': dis,
                'drug_name': drnames.get(drug, drug),
                'disease_name': dnames[dis],
                'label': int(drug in pos_dis),
                'has_path': bool(pp),
                'n_paths': len(pp),
                'text': text,
            }
    return out

v3_items = json.loads((V3 / 'work/full_items.json').read_text(encoding='utf-8'))

# Verify our default builder reproduces 100% of v3_items texts on main6!
check_main6 = build_universe(main6, targets_aug, genes_aug, max_paths=3, mode='default')
mismatches = sum(1 for k in v3_items if v3_items[k]['text'] != check_main6[k]['text'])
assert mismatches == 0, f'Main-6 reconstruction mismatch count: {mismatches}'

datasets = {
    'external7_default': build_universe(external7, targets_aug, genes_aug, max_paths=3, mode='default'),
    'main6_graph_removed': build_universe(main6, targets_aug, genes_aug, max_paths=3, mode='graph_removed'),
    'main6_bare_names': build_universe(main6, targets_aug, genes_aug, max_paths=3, mode='bare_names'),
    'main6_static_drkg': build_universe(main6, targets_static, genes_static, max_paths=3, mode='default'),
    'main6_hub_penalized': build_universe(main6, targets_aug, genes_aug, max_paths=3, mode='uniform_hub_penalized'),
    'main6_budget_1path': build_universe(main6, targets_aug, genes_aug, max_paths=1, mode='default'),
    'main6_budget_5paths': build_universe(main6, targets_aug, genes_aug, max_paths=5, mode='default'),
}

# Map existing cached texts from v3_items so zero duplicate API calls are made!
cached_text_to_v3key = {}
for k, rec in v3_items.items():
    cached_text_to_v3key.setdefault(rec['text'], k)

unique_new_texts = {}  # sha256 -> text
summary_stats = {}
for name, ds_dict in datasets.items():
    (WORK / f'{name}.json').write_text(json.dumps(ds_dict, ensure_ascii=False), encoding='utf-8')
    n_total = len(ds_dict)
    n_pos = sum(x['label'] for x in ds_dict.values())
    n_path = sum(x['has_path'] for x in ds_dict.values())
    n_pos_path = sum(x['label'] for x in ds_dict.values() if x['has_path'])
    n_reused = sum(1 for x in ds_dict.values() if x['text'] in cached_text_to_v3key)
    n_new = n_total - n_reused
    for x in ds_dict.values():
        t = x['text']
        if t not in cached_text_to_v3key:
            h_id = hashlib.sha256(t.encode('utf-8')).hexdigest()[:20]
            unique_new_texts[h_id] = t
    summary_stats[name] = {
        'total_pairs': n_total,
        'positives': n_pos,
        'path_covered_pairs': n_path,
        'path_covered_positives': n_pos_path,
        'reused_from_v3_cache': n_reused,
        'new_items_requiring_inference': n_new,
    }

# Also summarize external7 per-disease coverage table!
ext_cov = []
for dis in external7:
    sub = [x for x in datasets['external7_default'].values() if x['disease'] == dis]
    ext_cov.append({
        'disease': dis,
        'name': dnames[dis],
        'all_drugs': len(sub),
        'known_positives': sum(x['label'] for x in sub),
        'path_drugs': sum(x['has_path'] for x in sub),
        'path_positives': sum(x['label'] for x in sub if x['has_path']),
    })
(WORK / 'external7_coverage.json').write_text(json.dumps(ext_cov, indent=2, ensure_ascii=False), encoding='utf-8')
(WORK / 'unique_new_texts.json').write_text(json.dumps(unique_new_texts, ensure_ascii=False), encoding='utf-8')

# Track specifically which texts need DeepSeek scoring (external7_default + main6_graph_removed + main6_static_drkg)
deepseek_needed = {}
for ds_name in ['external7_default', 'main6_graph_removed', 'main6_static_drkg']:
    for x in datasets[ds_name].values():
        t = x['text']
        if t not in cached_text_to_v3key:
            h_id = hashlib.sha256(t.encode('utf-8')).hexdigest()[:20]
            deepseek_needed[h_id] = t
(WORK / 'deepseek_needed_texts.json').write_text(json.dumps(deepseek_needed, ensure_ascii=False), encoding='utf-8')

summary_stats['total_unique_new_texts_for_qwen_embedding'] = len(unique_new_texts)
summary_stats['total_unique_new_texts_for_deepseek_scoring'] = len(deepseek_needed)
(WORK / 'r2_dataset_summary.json').write_text(json.dumps(summary_stats, indent=2, ensure_ascii=False), encoding='utf-8')
print(json.dumps(summary_stats, indent=2))
print('\n=== External 7 Diseases Coverage ===')
for r in ext_cov:
    print(r)
