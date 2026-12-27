"""Clinical pharmacology categorization of all 54 mapped positive reference labels
across the 7 uninspected external rare/specialty autoimmune diseases.
"""
from pathlib import Path
import json, collections
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / 'data/processed'
WORK = Path(__file__).resolve().parent / 'work'
OUT = Path(__file__).resolve().parent / 'results'

dnames = json.loads((P / 'disease_names.json').read_text(encoding='utf-8'))
drnames = json.loads((P / 'drug_names.json').read_text(encoding='utf-8'))
ext_items = json.loads((WORK / 'external7_default.json').read_text(encoding='utf-8'))

EXT_DRUG_INFO = {
    'DrugBank::DB00073': ('Rituximab', 'Anti-CD20 monoclonal antibody biologic', 'A_DiseaseModifying_or_PrimarySpecific'),
    'DrugBank::DB00250': ('Dapsone', 'Sulfone immunomodulator (first-line DH / steroid-sparing pemphigus)', 'A_DiseaseModifying_or_PrimarySpecific'),
    'DrugBank::DB00443': ('Betamethasone', 'Systemic glucocorticoid', 'B_AntiInflammatory_or_Symptomatic'),
    'DrugBank::DB00620': ('Triamcinolone', 'Systemic glucocorticoid', 'B_AntiInflammatory_or_Symptomatic'),
    'DrugBank::DB00635': ('Prednisone', 'Systemic glucocorticoid', 'B_AntiInflammatory_or_Symptomatic'),
    'DrugBank::DB00741': ('Hydrocortisone', 'Systemic glucocorticoid', 'B_AntiInflammatory_or_Symptomatic'),
    'DrugBank::DB00860': ('Prednisolone', 'Systemic glucocorticoid', 'B_AntiInflammatory_or_Symptomatic'),
    'DrugBank::DB00959': ('Methylprednisolone', 'Systemic glucocorticoid', 'B_AntiInflammatory_or_Symptomatic'),
    'DrugBank::DB01234': ('Dexamethasone', 'Systemic glucocorticoid', 'B_AntiInflammatory_or_Symptomatic'),
    'DrugBank::DB01284': ('Cosyntropin (Tetracosactide)', 'ACTH analog', 'B_AntiInflammatory_or_Symptomatic'),
    'DrugBank::DB01285': ('Corticotropin', 'Adrenocorticotropic hormone', 'B_AntiInflammatory_or_Symptomatic'),
    'DrugBank::DB01380': ('Cortisone acetate', 'Systemic glucocorticoid', 'B_AntiInflammatory_or_Symptomatic'),
    'DrugBank::DB00297': ('Bupivacaine', 'Local anesthetic adjunct', 'C_Complication_or_Adjunct'),
    'DrugBank::DB00368': ('Norepinephrine', 'Vasopressor (acute anaphylactic / serum-sickness shock rescue)', 'C_Complication_or_Adjunct'),
    'DrugBank::DB00563': ('Methotrexate', 'Antimetabolite immunosuppressant', 'A_DiseaseModifying_or_PrimarySpecific'),
    'DrugBank::DB00688': ('Mycophenolate mofetil', 'IMPDH inhibitor immunosuppressant', 'A_DiseaseModifying_or_PrimarySpecific'),
    'DrugBank::DB01024': ('Mycophenolic acid', 'Active IMPDH inhibitor immunosuppressant', 'A_DiseaseModifying_or_PrimarySpecific'),
    'DrugBank::DB00993': ('Azathioprine', 'Purine antimetabolite immunosuppressant', 'A_DiseaseModifying_or_PrimarySpecific'),
    'DrugBank::DB01097': ('Leflunomide', 'Pyrimidine synthesis inhibitor DMARD', 'A_DiseaseModifying_or_PrimarySpecific'),
    'DrugBank::DB00722': ('Lisinopril', 'ACE inhibitor (scleroderma renal crisis organ complication)', 'C_Complication_or_Adjunct'),
    'DrugBank::DB01197': ('Captopril', 'ACE inhibitor (scleroderma renal crisis organ complication)', 'C_Complication_or_Adjunct'),
    'DrugBank::DB00806': ('Pentoxifylline', 'Hemorheologic microvascular / Raynaud complication agent', 'C_Complication_or_Adjunct'),
    'DrugBank::DB00531': ('Cyclophosphamide', 'Alkylating immunosuppressant', 'A_DiseaseModifying_or_PrimarySpecific'),
    'DrugBank::DB01013': ('Clobetasol / Pyridostigmine check', 'Check', 'A_DiseaseModifying_or_PrimarySpecific'),
    'DrugBank::DB00545': ('Pyridostigmine', 'Acetylcholinesterase inhibitor (first-line MG neuromuscular therapy)', 'A_DiseaseModifying_or_PrimarySpecific'),
    'DrugBank::DB01400': ('Neostigmine', 'Acetylcholinesterase inhibitor (MG neuromuscular therapy)', 'A_DiseaseModifying_or_PrimarySpecific'),
    'DrugBank::DB01010': ('Edrophonium', 'Short-acting anticholinesterase (MG diagnostic / cholinergic test)', 'C_Complication_or_Adjunct'),
    'DrugBank::DB01257': ('Eculizumab', 'Anti-C5 complement monoclonal antibody biologic (FDA-approved MG)', 'A_DiseaseModifying_or_PrimarySpecific'),
    'DrugBank::DB01364': ('Ephedrine', 'Sympathomimetic neuromuscular transmission adjunct in MG', 'B_AntiInflammatory_or_Symptomatic'),
    'DrugBank::DB00087': ('Alemtuzumab', 'Anti-CD52 lymphocyte-depleting monoclonal antibody', 'A_DiseaseModifying_or_PrimarySpecific'),
    'DrugBank::DB00570': ('Vinblastine', 'Vinca alkaloid macrophage-targeted therapy in refractory AIHA', 'A_DiseaseModifying_or_PrimarySpecific'),
    'DrugBank::DB01406': ('Danazol', 'Attenuated androgen steroid-sparing therapy in AIHA', 'A_DiseaseModifying_or_PrimarySpecific'),
    'DrugBank::DB00335': ('Atenolol', 'Beta-1 blocker (symptomatic adrenergic blockade in thyrotoxicosis)', 'B_AntiInflammatory_or_Symptomatic'),
    'DrugBank::DB00571': ('Propranolol', 'Non-selective beta-blocker (adrenergic blockade & T4->T3 inhibition)', 'B_AntiInflammatory_or_Symptomatic'),
    'DrugBank::DB01203': ('Nadolol', 'Non-selective beta-blocker (symptomatic adrenergic blockade)', 'B_AntiInflammatory_or_Symptomatic'),
}

rows = []
for k, rec in sorted(ext_items.items()):
    if rec['label'] != 1:
        continue
    dr = rec['drug']
    dis = rec['disease']
    inn, role, cat = EXT_DRUG_INFO.get(dr, (rec['drug_name'], 'Unclassified', 'B_AntiInflammatory_or_Symptomatic'))
    rows.append({
        'disease': dis,
        'disease_name': rec['disease_name'],
        'drug_id': dr,
        'canonical_name': inn,
        'drkg_synonym': rec['drug_name'],
        'clinical_category': cat,
        'pharmacological_role': role,
    })

df = pd.DataFrame(rows)
df.to_csv(OUT / 'external7_positive_label_clinical_audit_54.csv', index=False)
piv = df.pivot_table(index=['disease', 'disease_name'], columns='clinical_category', values='drug_id', aggfunc='count', fill_value=0).reset_index()
piv['Total'] = piv.iloc[:, 2:].sum(axis=1)
piv.to_csv(OUT / 'external7_positive_label_category_summary.csv', index=False)
print(piv.to_string(index=False))
