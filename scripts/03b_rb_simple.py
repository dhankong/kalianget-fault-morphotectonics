"""03b_rb_simple.py - Rotated block (RB) vs reference block (UB): the two basic tests only.
Test 2: is the crest orientation of RB different from UB (same formation)?  Test 3: is the difference in the sense expected for sinistral shear, i.e. toward the fault trend Y?
Only arithmetic: azimuth of each 100 m chord (from 03_rotated_block.py), length-weighted mean per 500 m segment (5 chords),
difference of segment means with Welch 95% interval (Welch 1947; t distribution). No doubled angles, no bootstrap.
Azimuths > 150 deg are written as azimuth - 180 (N-S chords near N0E) so that no crest straddles the 0/180 cut.
Excel: =SUMPRODUCT(az,len)/SUM(len) per segment; =T.TEST / T.INV.2T for the interval."""
import os, sys, json, numpy as np, pandas as pd
from scipy import stats
sys.path.insert(0, os.path.dirname(__file__))
import figstyle as FS
FS.style(); plt = FS.plt
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); R = os.path.join(ROOT, 'outputs'); O = os.path.join(R, '03b_rb_simple'); os.makedirs(O, exist_ok=True)
ch = pd.read_csv(os.path.join(R, '03_rotated_block', 'crest_chords_100m.csv')); ss = pd.read_csv(os.path.join(R, '03_rotated_block', 'simple_shear_rotation_test.csv'))
ch['az_c'] = np.where(ch.az > 150, ch.az - 180, ch.az)
rows = []
for b, d in ch.groupby('block'):
    d = d.reset_index(drop=True)
    for k in range(0, len(d), 5):
        q = d.iloc[k:k+5]; rows.append(dict(block=b, segment=k//5 + 1, n_chords=len(q), length_m=q.length.sum(), az_mean=(q.az_c*q.length).sum()/q.length.sum()))
seg = pd.DataFrame(rows); seg.to_csv(os.path.join(O, 'crest_segments_500m.csv'), index=False)
a = seg[seg.block == 'RB'].az_mean.values; u = seg[seg.block == 'UB'].az_mean.values
d = a.mean() - u.mean(); va, vu = a.var(ddof=1)/len(a), u.var(ddof=1)/len(u); se = np.sqrt(va + vu)
df = (va+vu)**2/(va**2/(len(a)-1) + vu**2/(len(u)-1)); t = stats.t.ppf(0.975, df); p = stats.ttest_ind(a, u, equal_var=False).pvalue
def ee(b):
    q = ch[ch.block == b]; return float(np.degrees(np.arctan2(q.E1.iloc[-1]-q.E0.iloc[0], q.N1.iloc[-1]-q.N0.iloc[0])) % 180)
res = dict(RB_mean=a.mean(), UB_mean=u.mean(), n_seg_RB=len(a), n_seg_UB=len(u), RB_range=[a.min(), a.max()], UB_range=[u.min(), u.max()], delta=d, se=se, df=df, ci_lo=d-t*se, ci_hi=d+t*se, p_welch=p,
           RB_endtoend=ee('RB'), UB_endtoend=ee('UB'), delta_endtoend=ee('RB')-ee('UB'),
           RB_chord_wmean=float((ch[ch.block=='RB'].az_c*ch[ch.block=='RB'].length).sum()/ch[ch.block=='RB'].length.sum()), UB_chord_wmean=float((ch[ch.block=='UB'].az_c*ch[ch.block=='UB'].length).sum()/ch[ch.block=='UB'].length.sum()))
json.dump(res, open(os.path.join(O, 'rb_simple_results.json'), 'w'), indent=1)
ys = ss[['Y_source', 'Y_az']].copy(); ys['phi_UB'] = (u.mean() - ys.Y_az) % 180; ys['phi_RB'] = (a.mean() - ys.Y_az) % 180; ys['change'] = ys.phi_RB - ys.phi_UB
ys['sense'] = np.where(ys.change < 0, 'CCW (toward Y)', 'CW (away from Y)'); ys.to_csv(os.path.join(O, 'angle_to_Y.csv'), index=False)
fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.4, 3.3), gridspec_kw={'width_ratios': [1, 1.25]})
for i, (b, v, col) in enumerate([('UB', u, '#756bb1'), ('RB', a, '#fd8d3c')]):
    ax.scatter(np.full(len(v), i) + np.linspace(-0.12, 0.12, len(v)), v, s=22, color=col, zorder=3); ax.hlines(v.mean(), i-0.3, i+0.3, color='k', lw=1.4)
Yw = float(ss.Y_az.iloc[0]); ax.axhline(Yw, color='C3', ls='--', lw=0.9); ax.text(1.45, Yw+1.5, 'Y = west fault zone', color='C3', ha='right', fontsize=6.5)
ax.set_xticks([0, 1]); ax.set_xticklabels([f'UB (n = {len(u)})', f'RB (n = {len(a)})']); ax.set_xlim(-0.5, 1.5); ax.set_ylabel('Crest azimuth of 500 m segments (° from N)'); FS.letter(ax, 'a')
ax.set_title(f'Δ = {d:.1f}° ({res["ci_lo"]:.1f} to {res["ci_hi"]:.1f}°)', fontsize=7.5)
x = np.arange(len(ys)); w = 0.36
bx.bar(x-w/2, ys.phi_UB, w, color='#756bb1', label='UB'); bx.bar(x+w/2, ys.phi_RB, w, color='#fd8d3c', label='RB')
bx.set_xticks(x); bx.set_xticklabels(['West FZ', 'East FZ', 'Strike-slip\nlines', 'Swath\naxis'], fontsize=6.5); bx.set_ylabel('Angle between crest and Y (°)'); bx.legend(frameon=False); FS.letter(bx, 'b')
fig.savefig(os.path.join(O, 'Fig_RB_simple.png')); plt.close(fig)
print(json.dumps(res, indent=1)); print(ys.round(1).to_string())
