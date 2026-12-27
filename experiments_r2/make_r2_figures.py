"""Generate publication-grade R2 figures (Figures 1-5) and redesigned color ACS TOC graphic.
Preserves monochrome Figure 1, updates Figure 4 with 30-draw weight dispersion (R3 §2.2),
adds Figure 5 (7 uninspected rare autoimmune diseases + prior-knowledge/graph ablations; R1 #1,#4, R2 #2,#3),
and creates an attractive color 3.25 x 1.75 in ACS TOC graphic (R1 #5).
"""
from pathlib import Path
import shutil, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, RegularPolygon, Polygon

ROOT = Path(__file__).resolve().parents[1]
V3 = ROOT / 'experiments_v3'
SUB1 = ROOT / 'submission_20260928'
R2 = Path(__file__).resolve().parent
RES = R2 / 'results'
FIG = R2 / 'figures'
FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    'font.family': 'Arial',
    'font.size': 8,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'pdf.fonttype': 42,
    'svg.fonttype': 'none',
    'axes.linewidth': 0.75,
})

BLUE = '#2B5B84'
TEAL = '#2A7B6F'
ORANGE = '#C86432'
SLATE = '#6E7F8D'
LIGHT_GRAY = '#D5DCE2'

def save_all(fig, name, is_toc=False):
    for ext in ['png', 'pdf', 'svg']:
        fig.savefig(FIG / f'{name}.{ext}', dpi=600 if is_toc else 300, bbox_inches=None if is_toc else 'tight', facecolor='white')
    fig.savefig(FIG / f'{name}.tiff', dpi=600, bbox_inches=None if is_toc else 'tight', facecolor='white', pil_kwargs={'compression': 'tiff_lzw'})
    plt.close(fig)

# 1. Preserve approved R1 Figure 1, Figure 2, Figure 3 identically
for stem in ['Figure1', 'Figure2', 'Figure3']:
    src_dir = (SUB1 / 'figures') if (SUB1 / 'figures' / f'{stem}.png').exists() else (V3 / 'figures')
    for ext in ['png', 'pdf', 'svg', 'tiff']:
        sp = src_dir / f'{stem}.{ext}'
        if not sp.exists():
            sp = V3 / 'figures' / f'{stem}.{ext}'
        if sp.exists():
            shutil.copy2(sp, FIG / f'{stem}.{ext}')

# 2. Upgraded Figure 4: (a) Mean weights, (b) 30-draw weight dispersion (IQR + individual draws), (c) Support-size sensitivity
fw = pd.read_csv(V3 / 'results/fusion_weights.csv')
diseases_6 = ['Disease::MONDO:0005147', 'Disease::MONDO:0005301', 'Disease::MONDO:0005306',
              'Disease::MONDO:0007915', 'Disease::MONDO:0008383', 'Disease::MONDO:0011849']
abbr_6 = ['T1D', 'MS', 'AS', 'SLE', 'RA', 'PsA']
w_mean = fw.groupby('disease')[['Qwen', 'TF-IDF', 'DeepSeek']].mean().loc[diseases_6]

fig, axs = plt.subplots(1, 3, figsize=(6.7, 2.75), gridspec_kw={'width_ratios': [0.92, 1.18, 1.05]})
im = axs[0].imshow(w_mean.to_numpy(), cmap='Blues', vmin=0, vmax=1, aspect='auto')
axs[0].set_xticks(range(3), ['Qwen', 'TF-IDF', 'DeepSeek'], fontsize=7.5)
axs[0].set_yticks(range(6), abbr_6, fontsize=7.5)
for i in range(6):
    for j in range(3):
        val = w_mean.iloc[i, j]
        axs[0].text(j, i, f'{val:.2f}', ha='center', va='center', color='white' if val > 0.58 else 'black', fontsize=7.5)
axs[0].set_title('a  Mean weights (30 draws)', loc='left', fontweight='bold', fontsize=8.5)

# Panel b: Per-disease 30-draw DeepSeek vs Regression (Qwen+TF-IDF or all 3 experts) dispersion
# Show boxplot/IQR of all 3 experts across the 6 diseases cleanly!
offsets = [-0.24, 0.0, 0.24]
exp_cols = [('Qwen', BLUE), ('TF-IDF', SLATE), ('DeepSeek', ORANGE)]
for e_idx, (col, color) in enumerate(exp_cols):
    for d_idx, d in enumerate(diseases_6):
        vals = fw[fw.disease == d][col].to_numpy()
        q25, q50, q75 = np.quantile(vals, [0.25, 0.50, 0.75])
        yp = d_idx + offsets[e_idx]
        axs[1].plot([vals.min(), vals.max()], [yp, yp], color=color, lw=0.75, alpha=0.65)
        axs[1].plot([q25, q75], [yp, yp], color=color, lw=2.6, solid_capstyle='butt')
        axs[1].scatter([q50], [yp], color='white', edgecolor=color, s=14, lw=1.0, zorder=4)
    axs[1].plot([], [], color=color, lw=2.4, label=col)
axs[1].set_yticks(range(6), abbr_6, fontsize=7.5)
axs[1].invert_yaxis()
axs[1].set_xlim(-0.03, 1.03)
axs[1].set_xlabel('Weight dispersion (min–IQR–max)', fontsize=7.5)
axs[1].legend(fontsize=6.5, loc='upper center', bbox_to_anchor=(0.5, -0.22), ncol=3, frameon=True, facecolor='white', handlelength=1.2, columnspacing=0.8)
axs[1].set_title('b  30-draw weight spread', loc='left', fontweight='bold', fontsize=8.5)

# Panel c: Support-size sensitivity
s_sz = pd.read_csv(V3 / 'results/support_size_metrics.csv')
v_sz = s_sz.groupby(['method', 'support_size']).AP.mean()
for m, c, lbl in [('PSCEF', BLUE, 'PSCEF'), ('RRF', SLATE, 'RRF'), ('Equal evidence fusion', ORANGE, 'Equal fusion'), ('Qwen literal LR', TEAL, 'Qwen LR')]:
    axs[2].plot([1, 3, 5], [v_sz.loc[m, k] for k in [1, 3, 5]], 'o-', label=lbl, color=c, lw=1.3, ms=3.5)
axs[2].set(xlabel='Positive supports (k)', ylabel='Macro AP', xticks=[1, 3, 5], ylim=(0, 0.75))
axs[2].legend(fontsize=6.8, loc='lower right', frameon=False)
axs[2].set_title('c  Support budget', loc='left', fontweight='bold', fontsize=8.5)
fig.tight_layout(w_pad=1.3)
save_all(fig, 'Figure4')

# 3. Figure 5: (a) External 7 Uninspected Rare/Specialty Autoimmune Diseases (30 draws)
#              (b) Prior-Knowledge & Graph-Evidence Controls on Primary 6 Diseases (30 draws)
ext_df = pd.read_csv(RES / 'external7_all_metrics.csv')
ab_sum = pd.read_csv(RES / 'main6_input_and_retrieval_ablations_summary.csv')

fig, axs = plt.subplots(1, 2, figsize=(6.7, 3.25), gridspec_kw={'width_ratios': [1.15, 1.0]})

ext_order = [
    ('pemphigus', 'Pemphigus'),
    ('dermatitis herpetiformis', 'Derm. herpetiformis'),
    ('systemic sclerosis', 'Systemic sclerosis'),
    ('serum sickness', 'Serum sickness'),
    ('myasthenia gravis', 'Myasthenia gravis'),
    ('autoimmune hemolytic anemia', 'Autoimmune hem. anemia'),
    ('thyrotoxicosis', 'Thyrotoxicosis'),
]
ext_piv = ext_df.groupby(['disease_name', 'method'])['AP'].mean().unstack('method')
y_pos = np.arange(len(ext_order) + 1)
pscef_vals = [ext_piv.loc[k, 'PSCEF'] for k, _ in ext_order] + [ext_piv['PSCEF'].mean()]
rrf_vals = [ext_piv.loc[k, 'RRF (same three experts)'] for k, _ in ext_order] + [ext_piv['RRF (same three experts)'].mean()]
qwen_vals = [ext_piv.loc[k, 'Qwen literal LR'] for k, _ in ext_order] + [ext_piv['Qwen literal LR'].mean()]
deep_vals = [ext_piv.loc[k, 'DeepSeek'] for k, _ in ext_order] + [ext_piv['DeepSeek'].mean()]

h_bar = 0.26
axs[0].barh(y_pos - h_bar, pscef_vals, height=h_bar, color=BLUE, label='PSCEF (frozen)')
axs[0].barh(y_pos, rrf_vals, height=h_bar, color=LIGHT_GRAY, edgecolor=SLATE, lw=0.5, label='RRF (same experts)')
axs[0].barh(y_pos + h_bar, qwen_vals, height=h_bar, color='#A7C7BE', label='Qwen literal LR')
axs[0].scatter(deep_vals, y_pos, color=ORANGE, s=16, zorder=5, label='DeepSeek')
axs[0].axhline(len(ext_order) - 0.5, color=SLATE, ls='--', lw=0.7)
axs[0].set_yticks(y_pos, [lbl for _, lbl in ext_order] + ['7-disease macro'])
axs[0].invert_yaxis()
axs[0].set_xlim(0, 1.0)
axs[0].set_xlabel('Average precision (30 support draws)')
axs[0].legend(fontsize=6.6, loc='lower right', frameon=True, facecolor='white', framealpha=0.92)
axs[0].set_title('a  External rare/specialty diseases', loc='left', fontweight='bold', fontsize=8.5)

# Panel b: Input & Graph Controls on Primary 6 Diseases
ctrl_order = [
    ('Full literal evidence (default)', 'Full evidence\n(DRKG + GLM)'),
    ('Static DRKG only (no GLM edges)', 'Static DRKG\n(no GLM edges)'),
    ('Uniform cost + hub-degree penalty', 'Uniform cost +\nhub penalty'),
    ('Graph-evidence removed (no-path template)', 'Graph evidence\nremoved'),
    ('Names-only (bare entity names)', 'Names-only\ncontrol'),
]
ab_piv = ab_sum.pivot(index='variant', columns='method', values='AP')
yc = np.arange(len(ctrl_order))
for col_m, clr, marker, lbl in [
    ('PSCEF (3 experts)', BLUE, 'o', 'PSCEF (3 experts)'),
    ('RRF (3 experts)', SLATE, 's', 'RRF (3 experts)'),
    ('Qwen literal LR', TEAL, '^', 'Qwen literal LR'),
    ('DeepSeek', ORANGE, 'D', 'DeepSeek'),
]:
    xs, ys = [], []
    for idx_c, (v_key, _) in enumerate(ctrl_order):
        if v_key in ab_piv.index and col_m in ab_piv.columns and pd.notna(ab_piv.loc[v_key, col_m]):
            xs.append(ab_piv.loc[v_key, col_m])
            ys.append(idx_c)
    axs[1].plot(xs, ys, marker=marker, ls='-' if len(xs) == len(ctrl_order) else '--', color=clr, lw=1.15, ms=4.5, label=lbl)

axs[1].set_yticks(yc, [lbl for _, lbl in ctrl_order], fontsize=7.3)
axs[1].invert_yaxis()
axs[1].set_xlim(0, 0.65)
axs[1].set_xlabel('6-disease macro AP (30 draws)')
axs[1].legend(fontsize=6.4, loc='upper center', bbox_to_anchor=(0.48, -0.20), ncol=2, frameon=True, facecolor='white')
axs[1].set_title('b  Evidence & prior-knowledge controls', loc='left', fontweight='bold', fontsize=8.5)
fig.tight_layout(w_pad=1.4)
save_all(fig, 'Figure5')

# 4. Attractive Publication-Grade Color TOC Graphic (Exact ACS size: 3.25 in x 1.75 in)
fig = plt.figure(figsize=(3.25, 1.75), dpi=600)
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 3.25)
ax.set_ylim(0, 1.75)
ax.axis('off')

def rbox(x, y, w, h, fc, ec, lw=0.85, pad=0.025):
    ax.add_patch(FancyBboxPatch((x + pad, y + pad), w - 2*pad, h - 2*pad,
                                boxstyle=f'round,pad={pad},rounding_size=0.055',
                                facecolor=fc, edgecolor=ec, lw=lw))

# Left Panel: Heterogeneous Evidence & 3 Experts
rbox(0.03, 0.06, 1.02, 1.63, '#F2F6FA', '#2B5B84', lw=0.9)
ax.text(0.54, 1.55, 'Heterogeneous Inputs', ha='center', va='center', fontsize=5.7, fontweight='bold', color='#1B3B58')

# Mini molecular path icon (Drug -> Gene -> Disease)
ax.plot([0.22, 0.54, 0.86], [1.34, 1.34, 1.34], color='#51728F', lw=1.0, zorder=2)
ax.add_patch(Circle((0.22, 1.34), 0.060, facecolor='#2A7B6F', edgecolor='white', lw=0.7, zorder=3))
ax.add_patch(RegularPolygon((0.54, 1.34), numVertices=4, radius=0.066, facecolor='#D99B26', edgecolor='white', lw=0.7, zorder=3))
ax.add_patch(RegularPolygon((0.86, 1.34), numVertices=6, radius=0.066, facecolor='#C86432', edgecolor='white', lw=0.7, zorder=3))
ax.text(0.22, 1.21, 'Drug', ha='center', va='center', fontsize=5.2, color='#263849')
ax.text(0.54, 1.21, 'Gene', ha='center', va='center', fontsize=5.2, color='#263849')
ax.text(0.86, 1.21, 'Disease', ha='center', va='center', fontsize=5.2, color='#263849')
ax.text(0.54, 1.08, '4,477 drugs (no-path kept)', ha='center', va='center', fontsize=4.9, style='italic', color='#4B6073')

# Three expert pills
experts_toc = [
    (0.80, 'Qwen3 Semantic LR', '#2B5B84'),
    (0.52, 'TF-IDF Lexical LR', '#56758F'),
    (0.24, 'DeepSeek Knowledge', '#C86432'),
]
for yy, lbl, col in experts_toc:
    rbox(0.11, yy - 0.10, 0.86, 0.21, col, col, lw=0.5, pad=0.015)
    ax.text(0.54, yy + 0.005, lbl, ha='center', va='center', fontsize=5.3, fontweight='bold', color='white')

# Center Panel: Positive-Support Calibration (PSCEF)
rbox(1.13, 0.06, 1.07, 1.63, '#FFF9F1', '#C86432', lw=0.95)
ax.text(1.665, 1.55, 'Positive Calibration', ha='center', va='center', fontsize=5.7, fontweight='bold', color='#8C3F19')

rbox(1.20, 1.18, 0.93, 0.27, '#FDEBD2', '#D98A3C', lw=0.7, pad=0.015)
ax.text(1.665, 1.315, '3 Known Positives (k = 3)\nUpper-tail rank evidence', ha='center', va='center', fontsize=5.0, fontweight='bold', color='#6E3213', linespacing=1.2)

# Stacked regime bars showing adaptive weight shift!
ax.text(1.665, 1.03, 'Adaptive Expert Weights', ha='center', va='center', fontsize=5.2, fontweight='bold', color='#3B3B3B')

# Bar 1: Shared pharmacopoeia (e.g., RA)
ax.text(1.22, 0.89, 'Shared class (RA):', ha='left', va='center', fontsize=4.9, color='#3B3B3B')
w_ra = [0.48, 0.33, 0.19]
x0 = 1.22
bw = 0.89
for frac, col in zip(w_ra, ['#2B5B84', '#56758F', '#C86432']):
    ax.add_patch(plt.Rectangle((x0, 0.73), bw * frac, 0.105, facecolor=col, edgecolor='white', lw=0.4))
    x0 += bw * frac

# Bar 2: Shifted pharmacopoeia (e.g., T1D / MG)
ax.text(1.22, 0.59, 'Shifted class (T1D / MG):', ha='left', va='center', fontsize=4.9, color='#3B3B3B')
w_t1d = [0.06, 0.02, 0.92]
x0 = 1.22
for frac, col in zip(w_t1d, ['#2B5B84', '#56758F', '#C86432']):
    ax.add_patch(plt.Rectangle((x0, 0.43), bw * frac, 0.105, facecolor=col, edgecolor='white', lw=0.4))
    x0 += bw * frac

ax.text(1.665, 0.23, 'Guards negative transfer\nNo negative calibration', ha='center', va='center', fontsize=4.9, color='#6E3213', linespacing=1.2)

# Right Panel: Ranked Candidates & Audit
rbox(2.28, 0.06, 0.94, 1.63, '#F1F8F6', '#2A7B6F', lw=0.9)
ax.text(2.75, 1.55, 'Prioritized Shortlist', ha='center', va='center', fontsize=5.7, fontweight='bold', color='#185249')

# Mini ranking bars (top candidates highlighted)
bar_y = [1.33, 1.18, 1.03, 0.88, 0.73]
bar_len = [0.72, 0.63, 0.54, 0.34, 0.20]
bar_col = ['#2A7B6F', '#2A7B6F', '#3B9486', '#9BB8B3', '#C4D6D2']
for by, bl, bc in zip(bar_y, bar_len, bar_col):
    ax.add_patch(plt.Rectangle((2.38, by - 0.042), bl, 0.085, facecolor=bc, edgecolor='none'))
ax.text(2.75, 0.57, 'Upper-tail score fusion', ha='center', va='center', fontsize=5.0, fontweight='bold', color='#185249')

rbox(2.34, 0.14, 0.82, 0.34, '#DCEEE9', '#2A7B6F', lw=0.65, pad=0.015)
ax.text(2.75, 0.31, '13 Autoimmune Tasks\n6 Primary + 7 Rare\nClinical & PU Audit', ha='center', va='center', fontsize=4.9, fontweight='bold', color='#185249', linespacing=1.18)

# Clean connecting chevrons / arrows between panels
for x_start, x_end in [(1.045, 1.14), (2.19, 2.29)]:
    ax.annotate('', xy=(x_end, 0.88), xytext=(x_start, 0.88),
                arrowprops={'arrowstyle': '-|>', 'color': '#34495E', 'lw': 1.1, 'mutation_scale': 8.5})

save_all(fig, 'TOC', is_toc=True)
print('ALL R2 FIGURES AND TOC GENERATED SUCCESSFULLY', flush=True)
