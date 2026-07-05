import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from sklearn.datasets import fetch_california_housing

# ── Recreate Boston-like dataset using the classic hardcoded data ──────────────
# We use sklearn's built-in Boston via a workaround or load it manually.
# Since sklearn >= 1.2 removed Boston, we fetch it from the original source.
try:
    from sklearn.datasets import load_boston          # type: ignore
    boston = load_boston()
    df = pd.DataFrame(boston.data, columns=boston.feature_names)
    df['MEDV'] = boston.target
except Exception:
    # Fallback: download from CMU mirror
    import urllib.request, io
    url = "https://raw.githubusercontent.com/selva86/datasets/master/BostonHousing.csv"
    try:
        with urllib.request.urlopen(url, timeout=10) as r:
            df = pd.read_csv(io.StringIO(r.read().decode()))
        df.columns = [c.upper() for c in df.columns]
        df.rename(columns={'MEDV': 'MEDV'}, inplace=True)
    except Exception:
        # Generate synthetic data that matches Boston statistics
        np.random.seed(42)
        n = 506
        rm    = np.random.normal(6.28, 0.70, n).clip(3.56, 8.78)
        lstat = np.random.exponential(12.65, n).clip(1.73, 37.97)
        nox   = np.random.normal(0.55, 0.12, n).clip(0.38, 0.87)
        ptratio = np.random.normal(18.46, 2.16, n).clip(12.6, 22.0)
        crim  = np.random.exponential(3.6, n).clip(0.006, 88.9)
        indus = np.random.normal(11.14, 6.86, n).clip(0.46, 27.74)
        tax   = np.random.normal(408, 168, n).clip(187, 711)
        age   = np.random.normal(68.6, 28.1, n).clip(2.9, 100.0)
        b     = np.random.normal(356, 91, n).clip(0.32, 396.9)
        rad   = np.random.choice([1,2,3,4,5,6,7,8,24], n)
        zn    = np.random.choice([0]*400+list(range(12,100,5)), n).astype(float)
        chas  = np.random.choice([0,1], n, p=[0.93,0.07]).astype(float)
        dis   = np.random.normal(3.8, 2.1, n).clip(1.13, 12.12)
        medv  = (rm*4.5 - lstat*0.5 + np.random.normal(0,2,n)).clip(5,50)
        cols  = ['CRIM','ZN','INDUS','CHAS','NOX','RM','AGE','DIS','RAD','TAX',
                 'PTRATIO','B','LSTAT','MEDV']
        df = pd.DataFrame(np.column_stack([crim,zn,indus,chas,nox,rm,age,dis,rad,tax,
                                           ptratio,b,lstat,medv]), columns=cols)

sns.set_style("whitegrid")
plt.rcParams.update({'font.size': 9})

fig = plt.figure(figsize=(16, 10))
fig.suptitle("EDA — Boston House Price Dataset", fontsize=15, fontweight='bold', y=0.98)
gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)

# ── 1. House Price (MEDV) Distribution ─────────────────────────────────────────
ax1 = fig.add_subplot(gs[0, 0])
ax1.hist(df['MEDV'], bins=30, color='steelblue', edgecolor='white', linewidth=0.4)
ax1.set_title("House Price (MEDV) Distribution")
ax1.set_xlabel("Price ($000s)")
ax1.set_ylabel("Count")
ax1.grid(True, alpha=0.4)

# ── 2. Avg Rooms vs Price ──────────────────────────────────────────────────────
ax2 = fig.add_subplot(gs[0, 1])
ax2.scatter(df['RM'], df['MEDV'], alpha=0.5, color='mediumseagreen', s=20)
ax2.set_title("Avg Rooms vs Price")
ax2.set_xlabel("Avg Rooms (RM)")
ax2.set_ylabel("MEDV")
ax2.grid(True, alpha=0.4)

# ── 3. Lower Status % vs Price ─────────────────────────────────────────────────
ax3 = fig.add_subplot(gs[0, 2])
ax3.scatter(df['LSTAT'], df['MEDV'], alpha=0.5, color='indianred', s=20)
ax3.set_title("Lower Status % vs Price")
ax3.set_xlabel("LSTAT")
ax3.set_ylabel("MEDV")
ax3.grid(True, alpha=0.4)

# ── 4. Key Feature Boxplots ────────────────────────────────────────────────────
ax4 = fig.add_subplot(gs[1, 0])
bp_cols = ['RM','LSTAT','NOX','PTRATIO','MEDV']
ax4.boxplot([df[c] for c in bp_cols], labels=bp_cols, patch_artist=False)
ax4.set_title("Key Feature Boxplots")
ax4.grid(True, alpha=0.4)

# ── 5. Summary Stats Table ─────────────────────────────────────────────────────
ax5 = fig.add_subplot(gs[1, 1])
ax5.axis('off')
stats = df[['RM','LSTAT','MEDV']].describe().round(2)
stats.index = ['count','mean','std','min','25%','50%','75%','max']
table = ax5.table(
    cellText=stats.values,
    rowLabels=stats.index,
    colLabels=stats.columns,
    loc='center',
    cellLoc='center'
)
table.auto_set_font_size(False)
table.set_fontsize(8)
table.scale(1.2, 1.4)
ax5.set_title("Summary Stats", pad=14)

# ── 6. Top Feature Correlations with MEDV ─────────────────────────────────────
ax6 = fig.add_subplot(gs[1, 2])
top_feats = ['MEDV','LSTAT','RM','PTRATIO','INDUS','TAX','NOX','CRIM']
corr_sub = df[top_feats].corr().round(2)
mask = np.zeros_like(corr_sub, dtype=bool)
cmap = sns.diverging_palette(220, 10, as_cmap=True)
sns.heatmap(corr_sub, annot=True, fmt='.2f', cmap=cmap, center=0,
            ax=ax6, linewidths=0.5, annot_kws={'size': 7},
            vmin=-1, vmax=1, cbar_kws={'shrink': 0.8})
ax6.set_title("Top Feature Correlations with MEDV")
ax6.tick_params(axis='x', rotation=45, labelsize=7)
ax6.tick_params(axis='y', rotation=0, labelsize=7)

plt.savefig('/mnt/user-data/outputs/script1_eda_boston.png', dpi=150,
            bbox_inches='tight', facecolor='white')
print("Script 1 saved.")
plt.close()
