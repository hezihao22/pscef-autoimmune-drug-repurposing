"""Step 5: Clinical Pharmacology Audit of All 144 Primary Positive Reference Labels,
Support-Composition Class Diagnostics, Top-10 Unlabelled Candidate Adjudication,
and Positive-Unlabelled (PU) Sensitivity / Propensity Evaluation.
Addresses Reviewer 1 Comment 3, Reviewer 2 Comment 3, and Reviewer 3 Sections 2.2 & 2.4.
"""
from pathlib import Path
import json, collections
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / 'data/processed'
V3 = ROOT / 'experiments_v3'
OUT = Path(__file__).resolve().parent / 'results'
OUT.mkdir(parents=True, exist_ok=True)

dnames = json.loads((P / 'disease_names.json').read_text(encoding='utf-8'))
drnames = json.loads((P / 'drug_names.json').read_text(encoding='utf-8'))
items = json.loads((V3 / 'work/full_items.json').read_text(encoding='utf-8'))
g = json.loads((V3 / 'work/graph.json').read_text(encoding='utf-8'))
diseases = g['diseases']
approved = sorted(g['drugs'])
approved_set = set(approved)

# Canonical INN names and pharmacological classifications for all unique positive drugs across the 6 primary diseases
# Category A: Primary disease-specific, etiological replacement, or disease-modifying therapy (DMARD / biologic / DMT)
# Category B: Systemic anti-inflammatory or symptomatic disease-flare / functional controller (glucocorticoid, ACTH, NSAID, symptomatic MS agent)
# Category C: Complication management, co-medication prophylaxis, or procedural local anesthetic adjunct
CANONICAL_DRUG_INFO = {
    # Insulins & T1D glycemic agents
    'DrugBank::DB00030': ('Regular human insulin', 'Insulin / glycemic replacement'),
    'DrugBank::DB00046': ('Insulin lispro', 'Insulin / glycemic replacement'),
    'DrugBank::DB00047': ('Insulin glargine', 'Insulin / glycemic replacement'),
    'DrugBank::DB00071': ('Insulin pork', 'Insulin / glycemic replacement'),
    'DrugBank::DB01307': ('Insulin detemir', 'Insulin detemir / glycemic replacement'),
    'DrugBank::DB01309': ('Insulin glulisine', 'Insulin / glycemic replacement'),
    'DrugBank::DB09564': ('Insulin degludec', 'Insulin / glycemic replacement'),
    'DrugBank::DB01278': ('Pramlintide', 'Amylin analog / adjunct glycemic therapy'),
    'DrugBank::DB00178': ('Ramipril', 'ACE inhibitor (diabetic nephropathy / vascular complication)'),
    # Biologics & targeted synthetic / conventional DMARDs / MS DMTs
    'DrugBank::DB00005': ('Etanercept', 'TNF-alpha inhibitor biologic'),
    'DrugBank::DB00051': ('Adalimumab', 'TNF-alpha inhibitor biologic'),
    'DrugBank::DB00065': ('Infliximab', 'TNF-alpha inhibitor biologic'),
    'DrugBank::DB06674': ('Golimumab', 'TNF-alpha inhibitor biologic'),
    'DrugBank::DB08904': ('Certolizumab pegol', 'TNF-alpha inhibitor biologic'),
    'DrugBank::DB09029': ('Secukinumab', 'IL-17A inhibitor biologic'),
    'DrugBank::DB05679': ('Ustekinumab', 'IL-12/23 inhibitor biologic'),
    'DrugBank::DB05676': ('Apremilast', 'PDE4 inhibitor (targeted synthetic DMARD)'),
    'DrugBank::DB00563': ('Methotrexate', 'Antimetabolite conventional DMARD'),
    'DrugBank::DB00795': ('Sulfasalazine', 'Aminosalicylate conventional DMARD'),
    'DrugBank::DB01097': ('Leflunomide', 'Pyrimidine synthesis inhibitor DMARD'),
    'DrugBank::DB01611': ('Hydroxychloroquine', 'Antimalarial immunomodulator DMARD'),
    'DrugBank::DB00608': ('Chloroquine', 'Antimalarial immunomodulator DMARD'),
    'DrugBank::DB00993': ('Azathioprine', 'Purine antimetabolite immunosuppressant'),
    'DrugBank::DB00688': ('Mycophenolate mofetil', 'IMPDH inhibitor immunosuppressant'),
    'DrugBank::DB00091': ('Cyclosporine', 'Calcineurin inhibitor immunosuppressant'),
    'DrugBank::DB00864': ('Tacrolimus', 'Calcineurin inhibitor immunosuppressant'),
    'DrugBank::DB00250': ('Dapsone', 'Sulfone neutrophil/immunomodulator'),
    'DrugBank::DB00859': ('Penicillamine', 'Chelating / historical DMARD'),
    'DrugBank::DB00995': ('Auranofin', 'Oral gold salt DMARD'),
    'DrugBank::DB09276': ('Sodium aurothiomalate', 'Injectable gold salt DMARD'),
    'DrugBank::DB00242': ('Cladribine', 'Purine nucleoside lymphocyte-depleting DMT'),
    'DrugBank::DB01204': ('Mitoxantrone', 'Topoisomerase II immunosuppressant DMT'),
    'DrugBank::DB05259': ('Glatiramer acetate', 'Immunomodulatory polypeptide MS DMT'),
    'DrugBank::DB08868': ('Fingolimod', 'S1P receptor modulator MS DMT'),
    'DrugBank::DB08880': ('Teriflunomide', 'DHODH inhibitor MS DMT'),
    'DrugBank::DB08908': ('Dimethyl fumarate', 'Nrf2-activating immunomodulator MS DMT'),
    'DrugBank::DB09122': ('Peginterferon beta-1a', 'Interferon beta MS DMT'),
    'DrugBank::DB06637': ('Dalfampridine', 'Potassium channel blocker (MS walking-speed symptomatic)'),
    'DrugBank::DB09061': ('Cannabidiol / Nabiximols', 'Cannabinoid (MS spasticity symptomatic)'),
    # Systemic glucocorticoids & corticotropins
    'DrugBank::DB00443': ('Betamethasone', 'Systemic glucocorticoid'),
    'DrugBank::DB00620': ('Triamcinolone', 'Systemic glucocorticoid'),
    'DrugBank::DB00635': ('Prednisone', 'Systemic glucocorticoid'),
    'DrugBank::DB00741': ('Hydrocortisone', 'Systemic glucocorticoid'),
    'DrugBank::DB00860': ('Prednisolone', 'Systemic glucocorticoid'),
    'DrugBank::DB00959': ('Methylprednisolone', 'Systemic glucocorticoid'),
    'DrugBank::DB01234': ('Dexamethasone', 'Systemic glucocorticoid'),
    'DrugBank::DB01380': ('Cortisone acetate', 'Systemic glucocorticoid'),
    'DrugBank::DB14539': ('Hydrocortisone acetate', 'Glucocorticoid ester'),
    'DrugBank::DB01284': ('Cosyntropin (Tetracosactide)', 'ACTH analog'),
    'DrugBank::DB01285': ('Corticotropin', 'Adrenocorticotropic hormone'),
    # NSAIDs & salicylates
    'DrugBank::DB00328': ('Indomethacin', 'NSAID'),
    'DrugBank::DB00461': ('Nabumetone', 'NSAID'),
    'DrugBank::DB00469': ('Tenoxicam', 'NSAID'),
    'DrugBank::DB00482': ('Celecoxib', 'COX-2 selective NSAID'),
    'DrugBank::DB00500': ('Tolmetin', 'NSAID'),
    'DrugBank::DB00554': ('Piroxicam', 'NSAID'),
    'DrugBank::DB00573': ('Fenoprofen', 'NSAID'),
    'DrugBank::DB00580': ('Valdecoxib', 'COX-2 selective NSAID (withdrawn)'),
    'DrugBank::DB00586': ('Diclofenac', 'NSAID'),
    'DrugBank::DB00605': ('Sulindac', 'NSAID'),
    'DrugBank::DB00712': ('Flurbiprofen', 'NSAID'),
    'DrugBank::DB00749': ('Etodolac', 'NSAID'),
    'DrugBank::DB00788': ('Naproxen', 'NSAID'),
    'DrugBank::DB00814': ('Meloxicam', 'NSAID'),
    'DrugBank::DB00861': ('Diflunisal', 'Salicylate NSAID'),
    'DrugBank::DB00939': ('Mefenamic acid', 'NSAID'),
    'DrugBank::DB00945': ('Aspirin', 'Salicylate NSAID / antiplatelet'),
    'DrugBank::DB00991': ('Oxaprozin', 'NSAID'),
    'DrugBank::DB01009': ('Ketoprofen', 'NSAID'),
    'DrugBank::DB01050': ('Ibuprofen', 'NSAID'),
    'DrugBank::DB01401': ('Choline magnesium trisalicylate', 'Salicylate NSAID'),
    'DrugBank::DB01600': ('Tiaprofenic acid', 'NSAID'),
    # Category C complication / prophylaxis / procedural adjuncts
    'DrugBank::DB00297': ('Bupivacaine', 'Local anesthetic (intra-articular / procedural analgesia)'),
    'DrugBank::DB00863': ('Ranitidine', 'H2-receptor antagonist (NSAID GI ulcer prophylaxis)'),
    'DrugBank::DB00153': ('Ergocalciferol (Vitamin D2)', 'Vitamin supplement (osteoporosis / steroid prophylaxis)'),
}

CATEGORY_C_DRUGS = {'DrugBank::DB00178', 'DrugBank::DB00297', 'DrugBank::DB00863', 'DrugBank::DB00153'}
GLUCOCORTICOID_ACTH = {
    'DrugBank::DB00443', 'DrugBank::DB00620', 'DrugBank::DB00635', 'DrugBank::DB00741',
    'DrugBank::DB00860', 'DrugBank::DB00959', 'DrugBank::DB01234', 'DrugBank::DB01380',
    'DrugBank::DB14539', 'DrugBank::DB01284', 'DrugBank::DB01285',
}
NSAID_DRUGS = {
    'DrugBank::DB00328', 'DrugBank::DB00461', 'DrugBank::DB00469', 'DrugBank::DB00482',
    'DrugBank::DB00500', 'DrugBank::DB00554', 'DrugBank::DB00573', 'DrugBank::DB00580',
    'DrugBank::DB00586', 'DrugBank::DB00605', 'DrugBank::DB00712', 'DrugBank::DB00749',
    'DrugBank::DB00788', 'DrugBank::DB00814', 'DrugBank::DB00861', 'DrugBank::DB00939',
    'DrugBank::DB00945', 'DrugBank::DB00991', 'DrugBank::DB01009', 'DrugBank::DB01050',
    'DrugBank::DB01401', 'DrugBank::DB01600',
}
SYMPTOMATIC_MS = {'DrugBank::DB06637', 'DrugBank::DB09061'}

def classify_positive(dis, dr):
    inn, mech = CANONICAL_DRUG_INFO.get(dr, (drnames.get(dr, dr), 'Other'))
    if dr in CATEGORY_C_DRUGS:
        cat = 'C_Complication_or_Adjunct'
    elif dr in GLUCOCORTICOID_ACTH or dr in NSAID_DRUGS or dr in SYMPTOMATIC_MS:
        cat = 'B_AntiInflammatory_or_Symptomatic'
    else:
        cat = 'A_DiseaseModifying_or_PrimarySpecific'
    broad_family = (
        'Complication/Adjunct' if dr in CATEGORY_C_DRUGS else
        'Glucocorticoid/ACTH' if dr in GLUCOCORTICOID_ACTH else
        'NSAID/Salicylate' if dr in NSAID_DRUGS else
        'Symptomatic neuro' if dr in SYMPTOMATIC_MS else
        'Insulin/Glycemic' if dis == 'Disease::MONDO:0005147' else
        'DMARD/Biologic/DMT'
    )
    return inn, mech, cat, broad_family

# Build complete 144-record audit table
mapping = collections.defaultdict(set)
for r in json.loads((P / 'exact_disease_map.json').read_text(encoding='utf-8')):
    mapping[r['drkg_id']].add(r['mondo'])
label_sources = collections.defaultdict(set)
with open(ROOT / 'data/raw/drkg.tsv', encoding='utf-8') as f:
    for line in f:
        h, r, t = line.rstrip().split('\t')
        if r in ('DRUGBANK::treats::Compound:Disease', 'Hetionet::CtD::Compound:Disease') and t in mapping:
            dr = h.replace('Compound::', 'DrugBank::')
            if dr in approved_set:
                for dis in mapping[t]:
                    label_sources[(dis, dr)].add(r.split('::')[0])

audit_144 = []
for dis in diseases:
    for dr in sorted(g['positives'][dis]):
        inn, mech, cat, fam = classify_positive(dis, dr)
        audit_144.append({
            'disease': dis,
            'disease_name': dnames[dis],
            'drug_id': dr,
            'canonical_name': inn,
            'drkg_synonym': drnames.get(dr, dr),
            'source_db': '+'.join(sorted(label_sources[(dis, dr)])),
            'clinical_category': cat,
            'broad_family': fam,
            'pharmacological_role': mech,
        })
audit_df = pd.DataFrame(audit_144)
audit_df.to_csv(OUT / 'positive_label_clinical_audit_144.csv', index=False)

cat_summary = audit_df.pivot_table(index=['disease', 'disease_name'], columns='clinical_category', values='drug_id', aggfunc='count', fill_value=0).reset_index()
cat_summary['Total'] = cat_summary.iloc[:, 2:].sum(axis=1)
cat_summary.to_csv(OUT / 'positive_label_category_summary.csv', index=False)

# Support-composition class diversity across 30 draws (R3 §2.2)
splits = json.loads((V3 / 'results/support_splits.json').read_text(encoding='utf-8'))
fw = pd.read_csv(V3 / 'results/fusion_weights.csv').set_index(['disease', 'seed'])
all_m = pd.read_csv(V3 / 'results/all_metrics.csv')
pscef_m = all_m[(all_m.method == 'PSCEF') & (all_m.subset == 'All drugs')].set_index(['disease', 'seed'])
rrf_m = all_m[(all_m.method == 'RRF (same three experts)') & (all_m.subset == 'All drugs')].set_index(['disease', 'seed'])

comp_rows = []
for sp_rec in splits:
    dis = sp_rec['disease']
    sd = sp_rec['seed']
    pos_drs = [k.split('|||')[0] for k in sp_rec['positive_support']]
    fams = [classify_positive(dis, dr)[3] for dr in pos_drs]
    cats = [classify_positive(dis, dr)[2] for dr in pos_drs]
    comp_rows.append({
        'disease': dis,
        'disease_name': dnames[dis],
        'seed': sd,
        'n_distinct_families': len(set(fams)),
        'all_steroid_or_nsaid': all(f in ('Glucocorticoid/ACTH', 'NSAID/Salicylate') for f in fams),
        'has_dmard_biologic_or_insulin': any(f in ('DMARD/Biologic/DMT', 'Insulin/Glycemic') for f in fams),
        'has_catC_complication': any(c == 'C_Complication_or_Adjunct' for c in cats),
        'families': ' + '.join(fams),
        'w_Qwen': float(fw.loc[(dis, sd), 'Qwen']),
        'w_TFIDF': float(fw.loc[(dis, sd), 'TF-IDF']),
        'w_DeepSeek': float(fw.loc[(dis, sd), 'DeepSeek']),
        'PSCEF_AP': float(pscef_m.loc[(dis, sd), 'AP']),
        'RRF_AP': float(rrf_m.loc[(dis, sd), 'AP']),
    })
comp_df = pd.DataFrame(comp_rows)
comp_df.to_csv(OUT / 'support_composition_30draws.csv', index=False)

# Clean-Label Sensitivity Analysis (excluding the 8 Category C complication/adjunct records from positive labels)
keys = np.array(sorted(items))
y_orig = np.array([items[k]['label'] for k in keys])
ds_arr = np.array([items[k]['disease'] for k in keys])
groups = {d: np.flatnonzero(ds_arr == d) for d in diseases}
y_clean = np.array([
    0 if (items[k]['label'] == 1 and items[k]['drug'] in CATEGORY_C_DRUGS) else items[k]['label']
    for k in keys
])
deepdict = json.loads((V3 / 'work/full_deepseek_combined.json').read_text(encoding='utf-8'))
deep = np.array([deepdict[k]['score'] for k in keys])
cache = V3 / 'work/base_cache'

def pct(v):
    return (rankdata(v, method='average') - 0.5) / len(v)

def eval_on_labels(y_vec, refit_source=False):
    import sys
    sys.path.insert(0, str(ROOT / 'experiments_v2'))
    from gpu_logistic import gpu_fit_predict
    from sklearn.preprocessing import normalize
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    X_full = None
    if refit_source:
        zf = np.load(V3 / 'work/full_embeddings.npz')
        assert list(zf['keys']) == list(keys)
        X_full = normalize(zf['embedding']).astype('float32')
        del zf
    rows = []
    for d in diseases:
        ix = groups[d]
        if not refit_source:
            z = np.load(cache / (d.split(':')[-1] + '.npz'))
            qwen_s, tfidf_s = z['qwen'], z['tfidf']
        else:
            tr = np.flatnonzero(ds_arr != d)
            vec = TfidfVectorizer(token_pattern=r'(?u)\b[\w:]+\b', ngram_range=(1, 2), max_features=15000)
            tf = vec.fit_transform([items[k]['text'] for k in keys[tr]])
            tq = vec.transform([items[k]['text'] for k in keys[ix]])
            lr = LogisticRegression(C=1, class_weight='balanced', max_iter=1000, solver='liblinear')
            lr.fit(tf, y_vec[tr])
            tfidf_s = lr.decision_function(tq)
            qwen_s = gpu_fit_predict(X_full[tr], y_vec[tr], X_full[ix], cs=(1,))[:, 0]
        base = np.column_stack([qwen_s, tfidf_s, deep[ix]])
        ranks = np.column_stack([pct(base[:, j]) for j in range(3)])
        for seed in range(100, 130):
            rng = np.random.default_rng(seed)
            sp = rng.choice(np.flatnonzero(y_vec[ix]), 3, replace=False)
            sn = rng.choice(np.flatnonzero(y_vec[ix] == 0), 3, replace=False)
            q = np.array(sorted(set(range(len(ix))) - set(sp) - set(sn)))
            a = -np.log(np.maximum(1.0 - ranks[sp], 1.0 / (2.0 * len(ranks)))).mean(axis=0)
            w = np.exp(a - a.max())
            w /= w.sum()
            s_pscef = np.exp(4.0 * (ranks - 1.0)) @ w
            s_rrf = np.sum(1.0 / (60.0 + len(ix) * (1.0 - ranks) + 0.5), axis=1)
            s_eq = np.exp(4.0 * (ranks - 1.0)) @ (np.ones(3) / 3.0)
            for m_name, sc in [('PSCEF', s_pscef), ('RRF (same three experts)', s_rrf), ('Equal evidence fusion', s_eq), ('Qwen literal LR', base[:, 0]), ('DeepSeek', base[:, 2])]:
                yy = y_vec[ix[q]]
                pos = np.flatnonzero(yy)
                un = np.flatnonzero(yy == 0)
                rks = [1 + np.sum((sc[q][un] > sc[q][p]) | ((sc[q][un] == sc[q][p]) & (keys[ix[q][un]] < keys[ix[q][p]]))) for p in pos]
                top = np.lexsort((keys[ix[q]], -sc[q]))[:10]
                rows.append({
                    'disease': d,
                    'seed': seed,
                    'method': m_name,
                    'AP': float(average_precision_score(yy, sc[q])),
                    'AUROC': float(roc_auc_score(yy, sc[q])),
                    'MRR': float(np.mean(1.0 / np.array(rks))),
                    'Recall10': float(yy[top].sum() / yy.sum()),
                    'RecallLift10': float((yy[top].sum() / yy.sum()) / (10.0 / len(yy))),
                })
    return pd.DataFrame(rows)

df_orig_eval = eval_on_labels(y_orig, refit_source=False)
df_clean_eval = eval_on_labels(y_clean, refit_source=True)
clean_comp = pd.concat([
    df_orig_eval.groupby(['method', 'disease'])[['AP', 'MRR', 'Recall10', 'RecallLift10']].mean().groupby('method').mean().assign(label_set='Frozen DRKG (144 positives)'),
    df_clean_eval.groupby(['method', 'disease'])[['AP', 'MRR', 'Recall10', 'RecallLift10']].mean().groupby('method').mean().assign(label_set='Clean Disease/Symptom Therapy (136 positives, excl. Category C)'),
]).reset_index()
clean_comp.to_csv(OUT / 'clean_label_sensitivity_summary.csv', index=False)

# Also per-disease T1D frozen vs clean!
t1d_clean = pd.concat([
    df_orig_eval[df_orig_eval.disease == 'Disease::MONDO:0005147'].groupby('method')[['AP', 'MRR', 'Recall10']].mean().assign(label_set='Frozen T1D (9 pos incl. ramipril)'),
    df_clean_eval[df_clean_eval.disease == 'Disease::MONDO:0005147'].groupby('method')[['AP', 'MRR', 'Recall10']].mean().assign(label_set='Clean T1D (8 glycemic pos, excl. ramipril)'),
]).reset_index()
t1d_clean.to_csv(OUT / 't1d_clean_label_comparison.csv', index=False)

# Top-10 Unlabelled Query Candidates Evidence Audit (60 drug-disease pairs at seed 100)
# Structured adjudication against FDA prescribing information, post-2020 approvals (post-DRKG), and published RCTs
TOP10_ADJUDICATION = {
    # T1D
    ('Disease::MONDO:0005147', 'DrugBank::DB01306'): ('Insulin aspart', 'Tier 1b: Omitted FDA-approved primary therapy', 'FDA-approved rapid-acting insulin analog for glycemic control in T1D (NovoLog, 2000); omitted from mapped DRKG T1D positives.'),
    ('Disease::MONDO:0005147', 'DrugBank::DB00451'): ('Levothyroxine', 'Tier 4: Comorbid endocrine spillover / no T1D efficacy', 'Thyroid hormone for autoimmune hypothyroidism (frequently comorbid with T1D), not a T1D treatment.'),
    ('Disease::MONDO:0005147', 'DrugBank::DB00368'): ('Norepinephrine', 'Tier 4: Unrelated critical-care vasopressor', 'Catecholamine vasopressor; counter-regulatory hormone, not a T1D treatment.'),
    ('Disease::MONDO:0005147', 'DrugBank::DB00731'): ('Nateglinide', 'Tier 4: Type 2 diabetes secretagogue spillover', 'Meglitinide insulin secretagogue indicated for T2D; ineffective without functional beta cells in established T1D.'),
    ('Disease::MONDO:0005147', 'DrugBank::DB00153'): ('Ergocalciferol', 'Tier 3: Nutritional supplement / exploratory trials', 'Vitamin D2 supplement; observational/adjunct studies in T1D, no approved disease-modifying efficacy.'),
    ('Disease::MONDO:0005147', 'DrugBank::DB00040'): ('Glucagon recombinant', 'Tier 3: FDA-approved acute complication rescue', 'FDA-approved emergency rescue therapy for severe insulin-induced hypoglycemia in T1D, not chronic disease control.'),
    ('Disease::MONDO:0005147', 'DrugBank::DB01436'): ('Alfacalcidol', 'Tier 2: Exploratory clinical trials only', '1-alpha-hydroxyvitamin D3; small exploratory beta-cell preservation trials, unapproved for T1D.'),
    ('Disease::MONDO:0005147', 'DrugBank::DB00026'): ('Anakinra', 'Tier 2: Completed RCT (negative primary endpoint)', 'IL-1R antagonist tested in multicenter Phase IIa RCT for recent-onset T1D (Lancet 2013); did not preserve stimulated C-peptide.'),
    ('Disease::MONDO:0005147', 'DrugBank::DB00169'): ('Cholecalciferol', 'Tier 3: Nutritional supplement / exploratory trials', 'Vitamin D3 supplement; adjunct immunomodulatory trials without approved T1D indication.'),
    ('Disease::MONDO:0005147', 'DrugBank::DB11094'): ('Vitamin D (NOS)', 'Tier 3: Nutritional supplement / exploratory trials', 'General vitamin D entry; unapproved as T1D therapy.'),
    # MS
    ('Disease::MONDO:0005301', 'DrugBank::DB00351'): ('Megestrol acetate', 'Tier 4: Steroid-backbone lexical/structural spillover', 'Synthetic progestin for cachexia/oncology; shares pregnadiene chemical nomenclature with corticosteroids.'),
    ('Disease::MONDO:0005301', 'DrugBank::DB00864'): ('Tacrolimus', 'Tier 2: Off-label immunosuppressant spillover', 'Calcineurin inhibitor used in transplant/autoimmune disease; not guideline DMT for MS (potential neurotoxicity).'),
    ('Disease::MONDO:0005301', 'DrugBank::DB00091'): ('Cyclosporine', 'Tier 2: Historical MS RCTs (toxicity-limited)', 'Tested in 1980s–1990s MS clinical trials; modest effect outweighed by nephrotoxicity/hypertension, not standard MS DMT.'),
    ('Disease::MONDO:0005301', 'DrugBank::DB00153'): ('Ergocalciferol', 'Tier 3: Guideline-monitored supplement / adjunct', 'Vitamin D deficiency correction is routine in MS management, though high-dose monotherapy RCTs are mixed.'),
    ('Disease::MONDO:0005301', 'DrugBank::DB05676'): ('Apremilast', 'Tier 4: Cross-disease PsA immunomodulator spillover', 'PDE4 inhibitor approved for PsA/psoriasis/Behcet; not established in MS.'),
    ('Disease::MONDO:0005301', 'DrugBank::DB00741'): ('Hydrocortisone', 'Tier 1b: Systemic glucocorticoid class (omitted)', 'Systemic corticosteroid class; clinical MS relapses typically prefer high-potency methylprednisolone/dexamethasone.'),
    ('Disease::MONDO:0005301', 'DrugBank::DB01285'): ('Corticotropin', 'Tier 1b: Omitted FDA-approved acute relapse therapy', 'Repository corticotropin injection (Acthar Gel) carries an FDA-approved indication for acute exacerbations of MS.'),
    ('Disease::MONDO:0005301', 'DrugBank::DB00531'): ('Cyclophosphamide', 'Tier 2: Established off-label rescue therapy', 'Used clinically as second/third-line rescue immunosuppression in fulminant or refractory MS.'),
    ('Disease::MONDO:0005301', 'DrugBank::DB02266'): ('Flufenamic acid', 'Tier 4: Source-disease NSAID spillover', 'Anthranilic acid NSAID; transfers from arthritis tasks without MS disease-modifying efficacy.'),
    ('Disease::MONDO:0005301', 'DrugBank::DB00795'): ('Sulfasalazine', 'Tier 2: Historical MS trial (unestablished)', 'Conventional DMARD transferred from RA/AS; early MS trials did not establish sustained benefit.'),
    # AS
    ('Disease::MONDO:0005306', 'DrugBank::DB06674'): ('Golimumab', 'Tier 1b: Omitted FDA-approved primary biologic', 'FDA-approved anti-TNF biologic (Simponi, 2009) for active ankylosing spondylitis; omitted from mapped DRKG AS labels.'),
    ('Disease::MONDO:0005306', 'DrugBank::DB00051'): ('Adalimumab', 'Tier 1b: Omitted FDA-approved primary biologic', 'FDA-approved first-line anti-TNF biologic (Humira, 2006) for active ankylosing spondylitis; omitted from mapped DRKG AS labels.'),
    ('Disease::MONDO:0005306', 'DrugBank::DB08904'): ('Certolizumab pegol', 'Tier 1b: Omitted FDA-approved primary biologic', 'FDA-approved anti-TNF biologic (Cimzia, 2013) for active ankylosing spondylitis; omitted from mapped DRKG AS labels.'),
    ('Disease::MONDO:0005306', 'DrugBank::DB05679'): ('Ustekinumab', 'Tier 2: Completed Phase III RCT (negative in AS)', 'IL-12/23 biologic approved for PsA/IBD, but Phase III trials in axial spondyloarthritis/AS failed to meet primary endpoints.'),
    ('Disease::MONDO:0005306', 'DrugBank::DB14539'): ('Hydrocortisone acetate', 'Tier 1b: Local/intra-articular glucocorticoid ester', 'Glucocorticoid ester used for local sacroiliac/peripheral joint injection; systemic steroids not recommended long-term in axial AS.'),
    ('Disease::MONDO:0005306', 'DrugBank::DB00547'): ('Desoximetasone', 'Tier 4: Topical corticosteroid spillover', 'Topical dermatologic corticosteroid; shares chemical pregnadiene tokens with systemic steroids.'),
    ('Disease::MONDO:0005306', 'DrugBank::DB00240'): ('Alclometasone', 'Tier 4: Topical corticosteroid spillover', 'Low-potency topical dermatologic corticosteroid; chemical nomenclature spillover.'),
    ('Disease::MONDO:0005306', 'DrugBank::DB00351'): ('Megestrol acetate', 'Tier 4: Steroid-backbone lexical/structural spillover', 'Progestin sharing pregna-4,6-diene nomenclature with glucocorticoids.'),
    ('Disease::MONDO:0005306', 'DrugBank::DB00838'): ('Clocortolone', 'Tier 4: Topical corticosteroid spillover', 'Topical dermatologic corticosteroid; chemical nomenclature spillover.'),
    ('Disease::MONDO:0005306', 'DrugBank::DB11921'): ('Deflazacort', 'Tier 2: Systemic glucocorticoid (off-label anti-inflammatory)', 'Systemic oxazoline glucocorticoid (FDA-approved for DMD; used as systemic anti-inflammatory steroid internationally).'),
    # SLE
    ('Disease::MONDO:0007915', 'DrugBank::DB00605'): ('Sulindac', 'Tier 1b: Symptomatic NSAID for lupus arthritis/serositis', 'NSAID used symptomatically for musculoskeletal pain and serositis in mild SLE (requires renal/hepatic monitoring).'),
    ('Disease::MONDO:0007915', 'DrugBank::DB00586'): ('Diclofenac', 'Tier 1b: Symptomatic NSAID for lupus arthritis/serositis', 'NSAID used symptomatically for lupus arthralgia/arthritis and serositis (with lupus nephritis caution).'),
    ('Disease::MONDO:0007915', 'DrugBank::DB00500'): ('Tolmetin', 'Tier 1b: Symptomatic NSAID for lupus arthritis/serositis', 'NSAID transferred from RA/AS; symptomatic musculoskeletal analgesia only.'),
    ('Disease::MONDO:0007915', 'DrugBank::DB00939'): ('Mefenamic acid', 'Tier 1b: Symptomatic NSAID class', 'NSAID analgesia; does not control systemic autoimmune organ damage.'),
    ('Disease::MONDO:0007915', 'DrugBank::DB01009'): ('Ketoprofen', 'Tier 1b: Symptomatic NSAID class', 'NSAID analgesia for arthralgia/serositis; requires renal caution in SLE.'),
    ('Disease::MONDO:0007915', 'DrugBank::DB00814'): ('Meloxicam', 'Tier 1b: Symptomatic NSAID for lupus arthritis', 'Preferential COX-2 NSAID commonly used for lupus arthritis/arthralgia.'),
    ('Disease::MONDO:0007915', 'DrugBank::DB00788'): ('Naproxen', 'Tier 1b: Guideline symptomatic NSAID for lupus arthritis/serositis', 'Standard NSAID used clinically for SLE musculoskeletal pain, fever, and mild serositis.'),
    ('Disease::MONDO:0007915', 'DrugBank::DB00482'): ('Celecoxib', 'Tier 1b: COX-2 NSAID for lupus arthritis', 'COX-2 inhibitor used clinically for SLE arthritis/serositis (with prothrombotic caution in antiphospholipid-positive SLE).'),
    ('Disease::MONDO:0007915', 'DrugBank::DB00995'): ('Auranofin', 'Tier 4: Historical RA gold-salt spillover', 'Oral gold DMARD for RA; not standard SLE therapy due to mucocutaneous and renal toxicity risks.'),
    ('Disease::MONDO:0007915', 'DrugBank::DB00554'): ('Piroxicam', 'Tier 1b: Symptomatic NSAID class', 'Long-acting NSAID transferred from RA/AS; symptomatic analgesia only.'),
    # RA
    ('Disease::MONDO:0008383', 'DrugBank::DB00547'): ('Desoximetasone', 'Tier 4: Topical corticosteroid spillover', 'Topical dermatologic corticosteroid; chemical nomenclature spillover.'),
    ('Disease::MONDO:0008383', 'DrugBank::DB09061'): ('Cannabidiol / Nabiximols', 'Tier 2: Exploratory pain/arthritis clinical trials', 'Sativex (nabiximols) showed analgesic improvement in a preliminary RA pain trial (Rheumatology 2006), not an approved RA DMARD.'),
    ('Disease::MONDO:0008383', 'DrugBank::DB08880'): ('Teriflunomide', 'Tier 2: Active metabolite of FDA-approved RA DMARD leflunomide', 'Active pharmacological metabolite of leflunomide (Arava, FDA-approved for RA); marketed separately as Aubagio for MS.'),
    ('Disease::MONDO:0008383', 'DrugBank::DB00591'): ('Fluocinolone acetonide', 'Tier 4: Topical/ophthalmic corticosteroid spillover', 'Topical/intravitreal corticosteroid; not systemic RA therapy.'),
    ('Disease::MONDO:0008383', 'DrugBank::DB00250'): ('Dapsone', 'Tier 2: Historical RA clinical trials', 'Demonstrated anti-inflammatory activity in second-line RA trials (1970s–1980s), superseded by modern DMARDs.'),
    ('Disease::MONDO:0008383', 'DrugBank::DB00242'): ('Cladribine', 'Tier 4: MS lymphocyte-depleting DMT spillover', 'Purine analog approved for MS/leukemia; not established for RA.'),
    ('Disease::MONDO:0008383', 'DrugBank::DB01222'): ('Budesonide', 'Tier 2: Controlled-ileal/oral glucocorticoid trial in RA', 'Modified-release/oral budesonide showed symptomatic efficacy comparable to prednisolone in double-blind RA trials.'),
    ('Disease::MONDO:0008383', 'DrugBank::DB00051'): ('Adalimumab', 'Tier 1b: Omitted FDA-approved cornerstone RA biologic', 'FDA-approved cornerstone anti-TNF biologic (Humira, 2002) for moderate-to-severe RA; omitted from mapped DRKG RA labels!'),
    ('Disease::MONDO:0008383', 'DrugBank::DB09029'): ('Secukinumab', 'Tier 2: Completed Phase III RCTs (unapproved in RA)', 'IL-17A biologic tested in Phase III RA trials (nurture/reassure); modest efficacy inferior to abatacept/anti-TNF, not approved for RA.'),
    ('Disease::MONDO:0008383', 'DrugBank::DB00351'): ('Megestrol acetate', 'Tier 4: Steroid-backbone lexical/structural spillover', 'Progestin sharing pregna-4,6-diene nomenclature with glucocorticoids.'),
    # PsA
    ('Disease::MONDO:0011849', 'DrugBank::DB00788'): ('Naproxen', 'Tier 1b: Omitted guideline first-line symptomatic NSAID', 'FDA-approved and GRAPPA/EULAR guideline first-line NSAID for symptomatic psoriatic arthritis; omitted from mapped DRKG PsA labels.'),
    ('Disease::MONDO:0011849', 'DrugBank::DB00608'): ('Chloroquine', 'Tier 4: Contraindicated / psoriasis exacerbation risk', 'Antimalarial transferred from RA/SLE; antimalarials can trigger or exacerbate psoriasis plaques and are avoided in PsA.'),
    ('Disease::MONDO:0011849', 'DrugBank::DB05259'): ('Glatiramer acetate', 'Tier 4: MS immunomodulator spillover', 'MS polypeptide DMT; no established clinical role in PsA.'),
    ('Disease::MONDO:0011849', 'DrugBank::DB00945'): ('Aspirin', 'Tier 1b: Symptomatic salicylate/NSAID analgesia', 'Salicylate transfers from RA/SLE; modern PsA practice prefers non-aspirin NSAIDs.'),
    ('Disease::MONDO:0011849', 'DrugBank::DB12917'): ('Bimekizumab', 'Tier 1a: Post-2020 FDA-approved biologic (Sept 2024)', 'Dual IL-17A/IL-17F inhibitor (Bimzelx) FDA-approved for active psoriatic arthritis in September 2024—4 years after DRKG 2020 freeze!'),
    ('Disease::MONDO:0011849', 'DrugBank::DB11569'): ('Ixekizumab', 'Tier 1b: Omitted FDA-approved primary biologic', 'IL-17A inhibitor (Taltz, FDA-approved Dec 2017) for active psoriatic arthritis; omitted from mapped DRKG PsA labels!'),
    ('Disease::MONDO:0011849', 'DrugBank::DB00178'): ('Ramipril', 'Tier 3: Cardiovascular comorbidity / T1D label spillover', 'ACE inhibitor for hypertension/nephropathy; reflects database comorbidity spillover rather than PsA joint efficacy.'),
    ('Disease::MONDO:0011849', 'DrugBank::DB00073'): ('Rituximab', 'Tier 2: Exploratory open-label trials (modest in PsA)', 'Anti-CD20 biologic approved for RA/pemphigus; small open-label PsA studies showed modest benefit compared with anti-TNF/IL-17.'),
    ('Disease::MONDO:0011849', 'DrugBank::DB09477'): ('Enalaprilat', 'Tier 4: Antihypertensive ACE inhibitor spillover', 'IV ACE inhibitor; cardiovascular comorbidity artifact.'),
    ('Disease::MONDO:0011849', 'DrugBank::DB01204'): ('Mitoxantrone', 'Tier 4: MS cytotoxic immunosuppressant spillover', 'Transferred from MS; cardiotoxicity/leukemia risk precludes PsA use.'),
}

preds = pd.read_csv(V3 / 'results/predictions_3seeds.csv.gz')
p100 = preds[(preds.method == 'PSCEF') & (preds.seed == 100)]
rrf100 = preds[(preds.method == 'RRF (same three experts)') & (preds.seed == 100)]

top10_rows = []
for dis in diseases:
    sub = p100[p100.disease == dis].sort_values(['score', 'key'], ascending=[False, True]).reset_index(drop=True)
    sub['pscef_query_rank'] = sub.index + 1
    r_sub = rrf100[rrf100.disease == dis].sort_values(['score', 'key'], ascending=[False, True]).reset_index(drop=True)
    r_ranks = {row['key']: idx + 1 for idx, row in r_sub.iterrows()}
    unl = sub[sub.label == 0].head(10)
    for u_idx, (_, row) in enumerate(unl.iterrows(), 1):
        dr = row['key'].split('|||')[0]
        inn, tier, note = TOP10_ADJUDICATION[(dis, dr)]
        top10_rows.append({
            'disease': dis,
            'disease_name': dnames[dis],
            'unlabelled_rank': u_idx,
            'pscef_query_rank': int(row['pscef_query_rank']),
            'rrf_query_rank': int(r_ranks[row['key']]),
            'drug_id': dr,
            'canonical_name': inn,
            'has_two_edge_path': bool(items[row['key']]['paths']),
            'evidence_tier': tier,
            'clinical_rationale': note,
        })
top10_df = pd.DataFrame(top10_rows)
top10_df.to_csv(OUT / 'top10_unlabelled_clinical_audit_60.csv', index=False)

# PU-Aware Sensitivity:
# (1) SCAR Propensity-Scaled PU-AP upper bound min(1, AP / c) and exact simulation of hidden positives;
# (2) Post-hoc Sensitivity Benchmark adding strictly Tier 1a/1b FDA-approved primary therapies discovered in Top-10 + SLE Belimumab/Chloroquine
#     WITHOUT changing supports or training (pure query evaluation sensitivity per R3 §2.4!)
ADJUDICATED_OMITTED_FDA_POSITIVES = {
    ('Disease::MONDO:0005147', 'DrugBank::DB01306'),  # Insulin aspart (T1D)
    ('Disease::MONDO:0005301', 'DrugBank::DB01285'),  # Corticotropin (MS FDA acute relapse)
    ('Disease::MONDO:0005306', 'DrugBank::DB06674'),  # Golimumab (AS FDA)
    ('Disease::MONDO:0005306', 'DrugBank::DB00051'),  # Adalimumab (AS FDA)
    ('Disease::MONDO:0005306', 'DrugBank::DB08904'),  # Certolizumab pegol (AS FDA)
    ('Disease::MONDO:0007915', 'DrugBank::DB11963') if 'DrugBank::DB11963' in approved_set else ('Disease::MONDO:0007915', 'DrugBank::DB08879'),  # Belimumab (SLE FDA)
    ('Disease::MONDO:0007915', 'DrugBank::DB00608'),  # Chloroquine (SLE)
    ('Disease::MONDO:0008383', 'DrugBank::DB00051'),  # Adalimumab (RA FDA)
    ('Disease::MONDO:0011849', 'DrugBank::DB12917'),  # Bimekizumab (PsA FDA 2024)
    ('Disease::MONDO:0011849', 'DrugBank::DB11569'),  # Ixekizumab (PsA FDA)
    ('Disease::MONDO:0011849', 'DrugBank::DB00788'),  # Naproxen (PsA FDA/guideline)
}

y_pu_adj = y_orig.copy()
added_pairs = []
for dis, dr in sorted(ADJUDICATED_OMITTED_FDA_POSITIVES):
    k = f'{dr}|||{dis}'
    if k in items and y_pu_adj[ keys == k ][0] == 0:
        y_pu_adj[keys == k] = 1
        added_pairs.append(k)

# Evaluate frozen query predictions (keeping identical 30 support splits!) against y_orig vs y_pu_adj
pu_rows = []
for d in diseases:
    ix = groups[d]
    z = np.load(cache / (d.split(':')[-1] + '.npz'))
    base = np.column_stack([z['qwen'], z['tfidf'], deep[ix]])
    ranks = np.column_stack([pct(base[:, j]) for j in range(3)])
    for seed in range(100, 130):
        rng = np.random.default_rng(seed)
        sp = rng.choice(np.flatnonzero(y_orig[ix]), 3, replace=False)
        sn = rng.choice(np.flatnonzero(y_orig[ix] == 0), 3, replace=False)
        q = np.array(sorted(set(range(len(ix))) - set(sp) - set(sn)))
        a = -np.log(np.maximum(1.0 - ranks[sp], 1.0 / (2.0 * len(ranks)))).mean(axis=0)
        w = np.exp(a - a.max()); w /= w.sum()
        s_pscef = np.exp(4.0 * (ranks - 1.0)) @ w
        s_rrf = np.sum(1.0 / (60.0 + len(ix) * (1.0 - ranks) + 0.5), axis=1)
        for m_name, sc in [('PSCEF', s_pscef), ('RRF (same three experts)', s_rrf), ('Qwen literal LR', base[:, 0]), ('DeepSeek', base[:, 2])]:
            yy0 = y_orig[ix[q]]
            yy1 = y_pu_adj[ix[q]]
            # Expected positive percentile rank (PU-invariant under SCAR!)
            p_ranks = pct(sc[q])
            pos_pct_mean = float(p_ranks[yy0 == 1].mean())
            top10 = np.lexsort((keys[ix[q]], -sc[q]))[:10]
            rec10 = float(yy0[top10].sum() / yy0.sum())
            lift10 = float(rec10 / (10.0 / len(yy0)))
            pu_rows.append({
                'disease': d,
                'seed': seed,
                'method': m_name,
                'AP_frozen_DRKG': float(average_precision_score(yy0, sc[q])),
                'AP_with_11_omitted_FDA': float(average_precision_score(yy1, sc[q])),
                'PU_Expected_Pos_Percentile': pos_pct_mean,
                'PU_RecallLift10': lift10,
                'SCAR_PU_AP_c080': float(min(1.0, average_precision_score(yy0, sc[q]) / 0.80)),
                'SCAR_PU_AP_c067': float(min(1.0, average_precision_score(yy0, sc[q]) / (2.0/3.0))),
            })
pu_df = pd.DataFrame(pu_rows)
pu_summary = pu_df.groupby(['method', 'disease']).mean(numeric_only=True).groupby('method').mean(numeric_only=True).reset_index()
pu_summary.to_csv(OUT / 'pu_aware_and_omitted_fda_sensitivity.csv', index=False)

print('=== POSITIVE LABEL CLINICAL AUDIT SUMMARY (144 RECORDS) ===')
print(cat_summary.to_string(index=False))
print('\n=== CLEAN LABEL SENSITIVITY (30 DRAWS MACRO) ===')
print(clean_comp.round(3).to_string(index=False))
print('\n=== T1D FROZEN vs CLEAN (EXCL. RAMIPRIL, 30 DRAWS) ===')
print(t1d_clean.round(3).to_string(index=False))
print('\n=== TOP-10 UNLABELLED EVIDENCE TIER BREAKDOWN (60 CANDIDATES) ===')
print(top10_df['evidence_tier'].value_counts().to_string())
print('\n=== PU-AWARE & OMITTED-FDA SENSITIVITY SUMMARY (30 DRAWS, ADDED PAIRS=' + str(len(added_pairs)) + ') ===')
print(pu_summary.round(3).to_string(index=False))
