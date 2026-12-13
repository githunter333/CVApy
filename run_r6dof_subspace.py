"""
run_r6dof_subspace.py
=====================
Do the windows of a record sort themselves by the space their local models
use? (cva_subspace)

    python run_r6dof_subspace.py                    # every record
    python run_r6dof_subspace.py linear "dead zone" cubic

For each record the sweep is run with neighbours by time, the subspace of
every window is compared with every other, and the windows are laid out on
a map. Two versions: each window with as many directions as its data
supports, and every window cut to the same number (the lowest order seen
in the record), which asks whether the leading directions themselves move.

Tables go to results/subspace/tables.txt, one page per record to
results/subspace/subspace_<record>.png.
"""
import contextlib
import io
import sys
from pathlib import Path

import numpy as np

import cva_plotting
from cva_subspace import (containment, embed, occupied_dimension,
                          subspace_distances, valley_ratio, window_subspaces)
from run_r6dof_spectra import RECORDS
from run_r6dof_sweep import slug, sweep

OUT = Path(__file__).parent / 'results' / 'subspace'


def evaluate(label):
    r = sweep(label, 'time')
    cl, run = r['cl'], r['run']
    idx = cl.use_idx
    wins = [run.windows[w] for w in idx]
    t = np.array([w.time for w in wins])
    order = np.array([w.rank_auto or w.rank for w in wins], float)
    loglev = np.log(r['lev'])
    cond = (cl.content['labels'] if getattr(cl, 'content', None)
            and cl.content['n_conditions'] == 2 else None)
    out = dict(t=t, order=order, loglev=loglev, cond=cond,
               verdict=getattr(cl, 'content', {}).get('verdict', ''))
    kmin = int(max(2, np.percentile(order, 5)))
    out['occupied'] = occupied_dimension(run)
    for key, dim in (('own', None), ('fixed', kmin)):
        sub = window_subspaces(run, idx, dim=dim)
        D = subspace_distances(sub)
        xy, share = embed(D)
        iu = np.triu_indices(len(D), 1)
        c = xy[:, 0]
        # how much of the first coordinate the level explains (cubic fit)
        ok = np.isfinite(loglev)
        fit = np.polyval(np.polyfit(loglev[ok], c[ok], 3), loglev[ok])
        r2 = 1 - np.var(c[ok] - fit) / max(np.var(c[ok]), 1e-300)
        out[key] = dict(
            dim=dim, k=np.array([q.shape[1] for q in sub]), D=D, xy=xy,
            share=share, median=float(np.median(D[iu])),
            p90=float(np.percentile(D[iu], 90)),
            level_r2=float(r2) if np.var(c) > 1e-12 else 0.0,
            order_corr=(float(abs(np.corrcoef(c, order)[0, 1]))
                        if order.std() > 0 and c.std() > 1e-9 else 0.0),
            valley=valley_ratio(c) if c.std() > 1e-9 else 1.0,
            full=bool(np.median([q.shape[1] for q in sub])
                      >= 0.8 * out['occupied']))
    out['kmin'] = kmin
    # containment of whole spaces: by size and by level
    sub = window_subspaces(run, idx)
    k = np.array([q.shape[1] for q in sub])
    C = containment(sub)

    def med(a, b):
        M = C[np.ix_(a, b)]
        M = M[M < 1 - 1e-12]
        return float(np.median(M)) if len(M) else 1.0
    q = np.quantile(loglev, [0.25, 0.75])
    quiet, loud = loglev <= q[0], loglev >= q[1]
    small, big = k <= np.percentile(k, 25), k >= np.percentile(k, 75)
    iu = np.triu_indices(len(C), 1)
    out['contain'] = dict(
        k=(int(k.min()), int(k.max())), all=float(np.median(C[iu])),
        low=float(np.percentile(C[iu], 5)),
        small_small=med(small, small), big_big=med(big, big),
        small_in_big=med(small, big) if k.max() > k.min() else 1.0,
        quiet_quiet=med(quiet, quiet), loud_loud=med(loud, loud),
        quiet_loud=med(quiet, loud))
    # two groups on the fixed-size map, against the condition test and
    # against level
    v = out['fixed']
    out['groups'] = None
    if v['valley'] <= 0.4 and v['median'] >= 0.05:
        from sklearn.cluster import KMeans
        g = KMeans(2, n_init=10, random_state=0).fit_predict(v['xy'][:, :2])
        if loglev[g == 1].mean() < loglev[g == 0].mean():
            g = 1 - g                              # 0 = quieter group
        lo = max(np.percentile(loglev[g == k], 5) for k in (0, 1))
        hi = min(np.percentile(loglev[g == k], 95) for k in (0, 1))
        both = (loglev >= lo) & (loglev <= hi) if hi > lo else \
            np.zeros(len(g), bool)
        out['groups'] = dict(
            labels=g, share=float(np.mean(g == 0)),
            agree=(float(np.mean(g == cond)) if cond is not None else None),
            overlap=float(both.mean()),
            band=(float(np.exp(lo - np.median(loglev))),
                  float(np.exp(hi - np.median(loglev)))) if hi > lo else None,
            runs=float(np.mean(np.diff(np.flatnonzero(np.diff(
                np.concatenate([[-1], g, [-1]])) != 0)))))
    return out


def describe(v):
    """One cloud, a curve, or groups, from the numbers. Groups are read
    only from the map with every window cut to the same size: when the
    number of directions varies, windows of different size are apart by
    that alone, and the map falls into one lump per order."""
    if v['median'] < 0.05:
        return ('one tight cloud' if not v['full'] else
                'one tight cloud (the windows fill the space the record '
                'occupies, so they cannot differ)')
    if v['dim'] is None:
        return ('ordered by model order' if v['order_corr'] >= 0.7
                else 'spread out')
    if v['valley'] <= 0.4:
        return 'separate groups'
    if v['level_r2'] >= 0.5:
        return 'a curve along the response level'
    return 'one spread-out cloud'


def table(label, e):
    print(f"\n{'=' * 78}\n{label}: {len(e['t'])} windows; order "
          f"{np.percentile(e['order'], 10):.0f} to "
          f"{np.percentile(e['order'], 90):.0f}; {e['verdict']}")
    print(f"  space the record's past block occupies (99.9% of its "
          f"variance): {e['occupied']} directions of 96")
    print(f"  {'directions kept':>28} {'median dist':>12} {'90% dist':>9} "
          f"{'map 1st/2nd':>12} {'level R2':>9} {'order r':>8} "
          f"{'valley':>7}   reading")
    for key, name in (('own', 'as many as each supports'),
                      ('fixed', f"the first {e['kmin']} in every window")):
        v = e[key]
        print(f"  {name:>28} {v['median']:12.3f} {v['p90']:9.3f} "
              f"{100*v['share'][0]:5.0f}%/{100*v['share'][1]:3.0f}% "
              f"{v['level_r2']:9.2f} {v['order_corr']:8.2f} "
              f"{v['valley']:7.2f}   {describe(v)}")
    c = e['contain']
    print(f"  whole spaces ({c['k'][0]} to {c['k'][1]} directions): the "
          f"smaller of a pair lies inside the larger to {c['all']:.3f} "
          f"(median; 5% of pairs below {c['low']:.3f})")
    print(f"    by size : smallest quarter among themselves "
          f"{c['small_small']:.3f}, largest quarter among themselves "
          f"{c['big_big']:.3f}, smallest inside largest "
          f"{c['small_in_big']:.3f}")
    print(f"    by level: quietest quarter among themselves "
          f"{c['quiet_quiet']:.3f}, loudest quarter among themselves "
          f"{c['loud_loud']:.3f}, quiet against loud "
          f"{c['quiet_loud']:.3f}")
    print("  (the fixed-size row is affected by which directions come "
          "first in a window; see cva_subspace)")
    print(f"  largest distance between any two windows: "
          f"{e['own']['D'].max():.2g} (own size), "
          f"{e['fixed']['D'].max():.2g} (fixed size)")
    g = e['groups']
    if g:
        print(f"  two groups on the fixed-size map: quieter group "
              f"{100*g['share']:.0f}% of the windows, mean stay "
              f"{g['runs']:.0f} windows"
              + (f"; agrees with the condition test in "
                 f"{100*g['agree']:.0f}% of windows"
                 if g['agree'] is not None else ''))
        if g['band']:
            print(f"  both groups occur at levels from {g['band'][0]:.2f} "
                  f"to {g['band'][1]:.2f} of the median; "
                  f"{100*g['overlap']:.0f}% of the windows are in that "
                  f"range, where level alone cannot say which")


def plot(label, e, save_path):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 4, figsize=(19, 9.5))
    rel = np.exp(e['loglev'] - np.median(e['loglev']))
    for row, (key, name) in enumerate(
            (('own', 'each window keeps as many directions as its data '
                     'supports'),
             ('fixed', f"every window cut to its first {e['kmin']} "
                       f"directions; caution: which come first moves with "
                       f"the excitation"))):
        v = e[key]
        xy = v['xy']
        ax = axes[row, 0]
        sc = ax.scatter(xy[:, 0], xy[:, 1], c=np.log10(rel), s=12,
                        cmap='coolwarm')
        fig.colorbar(sc, ax=ax, label='log10(response level / median)')
        ax.set_title(f"Map of the windows, coloured by response level\n"
                     f"({name})", fontsize=9, loc='left')
        ax = axes[row, 1]
        if e['cond'] is not None:
            for k, (col, nm) in enumerate((('tab:blue', 'quieter condition'),
                                           ('tab:red', 'louder condition'))):
                m = e['cond'] == k
                ax.scatter(xy[m, 0], xy[m, 1], s=12, color=col,
                           label=f"{nm} ({m.sum()} windows)")
            ax.legend(fontsize=8)
            ax.set_title('Same map, coloured by the condition test',
                         fontsize=9, loc='left')
        else:
            sc = ax.scatter(xy[:, 0], xy[:, 1], c=e['order'], s=12,
                            cmap='viridis')
            fig.colorbar(sc, ax=ax, label='states the window supports')
            ax.set_title('Same map, coloured by model order', fontsize=9,
                         loc='left')
        for a in axes[row, :2]:
            a.set_xlabel(f"map coordinate 1 "
                         f"({100*v['share'][0]:.0f}% of the spread)")
            a.set_ylabel(f"map coordinate 2 "
                         f"({100*v['share'][1]:.0f}%)")
            a.set_aspect('equal', adjustable='datalim')
            a.grid(True, alpha=0.3)
        ax = axes[row, 2]
        ax.semilogx(rel, xy[:, 0], '.', color='0.3', ms=4,
                    label=f"one window; level explains "
                          f"{100*v['level_r2']:.0f}% of coordinate 1")
        ax.set_xlabel('response level in the window / median')
        ax.set_ylabel('map coordinate 1')
        ax.set_title('Does the space follow the level?', fontsize=9,
                     loc='left')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3, which='both')
        ax = axes[row, 3]
        iu = np.triu_indices(len(v['D']), 1)
        ax.hist(v['D'][iu], bins=60, range=(0, 1), color='tab:gray',
                label=f"all pairs of windows: median "
                      f"{v['median']:.3f}, 90% below {v['p90']:.3f}")
        ax.set_xlabel('distance between two windows\' spaces\n'
                      '(0 = same, 1 = nothing shared)')
        ax.set_ylabel('pairs')
        ax.set_title(f"How far apart the windows are. Reading: "
                     f"{describe(v)}", fontsize=9, loc='left')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
    fig.suptitle(f"{label}: the space each window's local model uses "
                 f"(neighbours by time; {e['verdict']})", fontsize=12,
                 wrap=True)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(save_path, dpi=110)
    plt.close(fig)


def main(only=None):
    cva_plotting.set_show(False)
    OUT.mkdir(parents=True, exist_ok=True)
    text = io.StringIO()
    res = {}
    for label in RECORDS:
        if only and label not in only:
            continue
        print(f"sweeping {label} ...", flush=True)
        e = evaluate(label)
        res[label] = e
        with contextlib.redirect_stdout(text):
            table(label, e)
        plot(label, e, OUT / f"subspace_{slug(label)}.png")
    (OUT / 'tables.txt').write_text(text.getvalue(), encoding='utf-8')
    print(text.getvalue())
    return res


if __name__ == '__main__':
    main(only=sys.argv[1:] or None)
