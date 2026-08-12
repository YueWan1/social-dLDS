"""Figure 6d: investigation frames left unexpressed as units accumulate.

Plotted as what each representation *misses* rather than what it covers, on a
log axis, so that the second and third operator read as order-of-magnitude
steps instead of a flat line under the ceiling.

dLDS operators accumulate as a greedy union over the engaged frames
(|c| > 0.05); keypoint-MoSeq syllables accumulate by usage rank, since each
frame carries exactly one. Both curves use the same denominator, the full set
of investigation frames, but they are not counts of the same quantity.

Outputs are written to the Figure 6 stage directory.
"""
import numpy as np
import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams.update({
    'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',
    'font.family': 'sans-serif', 'font.size': 9,
    'axes.labelsize': 10, 'axes.titlesize': 10,
    'xtick.labelsize': 8.5, 'ytick.labelsize': 8.5, 'legend.fontsize': 8.5,
    'axes.linewidth': 0.9, 'xtick.major.width': 0.9, 'ytick.major.width': 0.9,
})

from dlds_release.paths import (
    DERIVED,
    dyadic_cs_dir,
    feature27_dir,
    moseq_results,
    out_dir,
)

RUN = dyadic_cs_dir()
FEAT = feature27_dir()
RES = moseq_results('dyadic')
# Only the substantive-syllable list is taken from this table, and it ships in
# the repository; the recomputed copy is used when it is present.
NPZ = DERIVED / 'dyadic' / 'syllable_behavior_selectivity.npz'
OUT = out_dir('fig06')
F2, F3, F6 = 1, 2, 5
THR = 0.05

DLDS_COL = '#1f6fb2'
MOSEQ_COL = '#7f7f7f'

# Substantive syllables with at least 0.5% usage
d = np.load(NPZ)
SUB = sorted(int(s) for s in d['sub'])

# Load aligned syllable labels and substrate coefficients
SYv, C2v, C3v, C6v = [], [], [], []
with h5py.File(RES, 'r') as f:
    hk = {k.replace('mouse', ''): k for k in f.keys()}
    for sid in range(1, 71):
        s3 = f'{sid:03d}'
        cp = RUN / f'cs_mouse{s3}.npy'; lp = FEAT / f'cleaned_label_mouse{s3}.npy'
        if s3 not in hk or not (cp.exists() and lp.exists()):
            continue
        cs = np.load(cp); lb = np.load(lp); syl = f[hk[s3]]['syllable'][:].astype(int)
        T = min(cs.shape[1], len(lb), len(syl))
        m = lb[:T] == 1
        SYv.append(syl[:T][m]); C2v.append(cs[F2][:T][m])
        C3v.append(cs[F3][:T][m]); C6v.append(cs[F6][:T][m])
SY = np.concatenate(SYv)
E2 = np.abs(np.concatenate(C2v)) > THR
E3 = np.abs(np.concatenate(C3v)) > THR
E6 = np.abs(np.concatenate(C6v)) > THR
N = SY.size
print(f'investigation frames: {N}')

# Greedy cumulative dLDS union, reported as the frames still unexpressed
ops = {'f_2': E2, 'f_3': E3, 'f_6': E6}
remaining, covered = list(ops), np.zeros(N, bool)
order, miss_n = [], []
while remaining:
    best, best_gain = None, -1
    for k in remaining:
        gain = int((ops[k] & ~covered).sum())
        if gain > best_gain:
            best_gain, best = gain, k
    covered |= ops[best]
    order.append(best)
    miss_n.append(int((~covered).sum()))
    remaining.remove(best)
dlds_miss = 100 * np.array(miss_n) / N
print('dLDS greedy order:', order)
for o, mn, mp in zip(order, miss_n, dlds_miss):
    print(f'  after {o:<4} unexpressed {mn:>6}  ({mp:.3f}%)')

# Complementarity: the frames the first operator leaves are the frames the
# other two carry.  Reported against their own engagement rate, without which
# the conditional rate cannot be judged.
lone = ~ops[order[0]]
rescued = float((ops[order[1]] | ops[order[2]])[lone].mean())
turn_rate = float((ops[order[1]] | ops[order[2]]).mean())
print(f'{int(lone.sum())} frames outside {order[0]}; {100*rescued:.2f}% of them '
      f'engage {order[1]} or {order[2]}, which are engaged on '
      f'{100*turn_rate:.2f}% of investigation frames overall '
      f'(lift {rescued/turn_rate:.2f}x)')

# Cumulative keypoint-MoSeq coverage ranked by usage, as its complement
cnt = np.array(sorted((int((SY == s).sum()) for s in SUB), reverse=True), dtype=float)
moseq_cov = 100 * np.cumsum(cnt) / N
moseq_miss = 100 - moseq_cov
floor = float(moseq_miss[-1])
n95 = int(np.searchsorted(moseq_cov, 95.0) + 1)
print(f'MoSeq-28 floor {floor:.2f}% ({int(round(floor / 100 * N))} frames); '
      f'{n95} of 28 syllables reach 95%; '
      f'ratio to the dLDS endpoint {floor / dlds_miss[-1]:.0f}x')

# ------------------------------------------------------------------ figure
Y_LO, Y_HI = 0.013, 300
fig, ax = plt.subplots(1, 1, figsize=(6.0, 4.7))
ax.set_yscale('log')
ax.set_ylim(Y_LO, Y_HI)
ax.set_xlim(0.0, 29.8)

# The syllable floor, read off the y-axis and dropped to the unit count at
# which it is reached; both legs are guides to the same point.
ax.plot([0.0, len(moseq_miss)], [floor] * 2, color=MOSEQ_COL, lw=1.1,
        ls=(0, (2, 2)), alpha=0.8, zorder=1)
ax.plot([len(moseq_miss)] * 2, [Y_LO, floor], color=MOSEQ_COL, lw=1.1,
        ls=(0, (2, 2)), alpha=0.8, zorder=1)

xm = np.arange(1, len(moseq_miss) + 1)
ax.plot(xm, moseq_miss, '-o', color=MOSEQ_COL, ms=4.8, lw=2.0, zorder=3,
        label='keypoint-MoSeq syllables')
xd = np.arange(1, len(dlds_miss) + 1)
ax.plot(xd, dlds_miss, '-o', color=DLDS_COL, ms=8.5, lw=3.0, zorder=6,
        label='dLDS substrate operators')

# One label per operator point: the cumulative union, and the frames it still
# leaves unexpressed.  Built without a backslash inside an f-string expression,
# which is a syntax error before Python 3.12.
sym = [o.replace('_', '_{') + '}' for o in order]
join = ' \\cup '
for i, (x, y, n_) in enumerate(zip(xd, dlds_miss, miss_n)):
    expr = join.join(sym[:i + 1])
    ax.annotate('$' + expr + '$   ' + format(n_, ',') + ' frames left',
                (x, y), textcoords='offset points', xytext=(13, 0),
                fontsize=12.5, color=DLDS_COL, ha='left', va='center')

floor_tick = f'{floor:.1f}'
ax.set_yticks([0.02, 0.1, 1, floor, 10, 100])
ax.set_yticklabels(['0.02', '0.1', '1', floor_tick, '10', '100'])
for lab in ax.get_yticklabels():
    if lab.get_text() == floor_tick:
        lab.set_color(MOSEQ_COL)
ax.minorticks_off()
ax.set_xticks([1, 5, 10, 15, 20, 25, 28])
ax.set_xlabel('number of operators / syllables', fontsize=13)
ax.set_ylabel('investigation frames\nnot expressed (%, log scale)', fontsize=13)
ax.set_title('Expressivity of behavioral units during investigation',
             fontsize=13, loc='left')
ax.tick_params(axis='both', labelsize=12)
ax.legend(loc='upper right', bbox_to_anchor=(0.995, 1.005),
          frameon=True, framealpha=0.95, fontsize=12)
for sp in ('top', 'right'):
    ax.spines[sp].set_visible(False)
ax.grid(axis='y', alpha=0.18, which='major')

fig.subplots_adjust(left=0.155, right=0.97, top=0.90, bottom=0.145)
main_out = OUT / 'fig_main6d_invest_expressivity.pdf'
fig.savefig(main_out, facecolor='white', bbox_inches='tight')
print('wrote', main_out)
plt.close(fig)
