# STEP 9b: evaluation of the 76 leave-one-dataset-out runs (LoRA and U-Net). No training and no GPU needed.
# I run only this cell. The old results.json is not touched; the new results go to experiments/results_lodo.json.
import json
from google.colab import drive
drive.mount('/content/drive')

if 'SPL_LODO' not in globals():  # new session: run steps 1 to 6 of this notebook first (definitions and data only)
    notebook = json.load(open('/content/drive/MyDrive/Colab Notebooks/Fill Q journal materials.ipynb'))
    step = ''
    for cell in notebook['cells']:
        text = ''.join(cell['source'])
        if cell['cell_type'] == 'markdown' and text.startswith('#'):
            step = text.split('\n')[0]
        elif cell['cell_type'] == 'code' and step.startswith(tuple(f'## Step {n}.' for n in range(1, 7))):
            print(step, flush=True)
            text = '\n'.join(l for l in text.split('\n') if not l.startswith('assert DEV'))  # the GPU check is for training
            exec(text, globals())

import shutil
from scipy import stats

ARCHS = {'unet': 'U-Net', 'lora': 'LoRA'}
SEEDS = range(4)
# Images of the held-out dataset on which the temperature of a DHO member is fitted. As in the main experiment this is
# the validation part. Only BUS-UCLM also uses its training part, because its validation part has just 13 images of
# 3 patients. This is allowed: the member was not trained on any image of its held-out dataset. The rule was fixed
# before the results were seen; the two other possible rules are evaluated as a check ('val only', 'train+val').
HO_PARTS = {d: ('val',) for d in ALL_SETS}
HO_PARTS['BUS-UCLM'] = ('train', 'val')
VAL_ONLY = {d: ('val',) for d in ALL_SETS}
TRAIN_VAL = {d: ('train', 'val') for d in ALL_SETS}


def part_idx(d, parts):
    return np.concatenate([SPL_LODO[d][p] for p in parts])


def load_lodo(tag, unseen, held=None):
    """Stored logits (int8, 0.1 steps) of one run, after checking that it was trained on the right datasets."""
    info = json.load(open(f'{EXP}/runs/{tag}/done.json'))
    train = [d for d in ALL_SETS if d not in (unseen, held)]
    assert sorted(info['train_sets']) == sorted(train), f'{tag}: trained on {info["train_sets"]}'
    shutil.copy(f'{EXP}/runs/{tag}/preds.npz', '/content/_lodo.npz')
    with np.load('/content/_lodo.npz') as z:
        L = {d: z[f'{d}__val'] for d in train}
        for d in (unseen, held):
            if d:
                L[d] = z[f'{d}__all']
                assert len(L[d]) == len(SPL_LODO[d]['Y']), f'{tag}: wrong number of images for {d}'
    dice = np.concatenate([dice_np(L[d] > 0, SPL_LODO[d]['Y'][SPL_LODO[d]['val']] > 0) for d in train]).mean()
    assert abs(dice - info['best_val_dice']) < 0.01, f'{tag}: validation Dice {dice:.4f}, in the log {info["best_val_dice"]:.4f}'
    return dict(tag=tag, train=train, held=held, L=L)


def fit_T_lodo(pairs):
    """Same temperature fit as fit_T in step 8 (every second pixel, 400 values from 0.3 to 12). The stored logits have
    only 255 different values, so the pixels are counted once per value and the result is exact."""
    c = np.zeros((2, 255))
    for lg, y in pairs:
        v, m = lg[:, ::2, ::2].astype(np.int16) + 127, y[:, ::2, ::2] > 0
        c[0] += np.bincount(v[~m], minlength=255)
        c[1] += np.bincount(v[m], minlength=255)
    z = np.arange(-127, 128) / 10.0
    grid = np.exp(np.linspace(np.log(0.3), np.log(12), 400))
    nll = [(c[0] * np.logaddexp(0, z / T) + c[1] * np.logaddexp(0, -z / T)).sum() for T in grid]
    return float(grid[int(np.argmin(nll))])


@torch.no_grad()
def score(logits, temps, Y, bs=32):
    """Averages the calibrated probabilities of the members and returns the measures of step 8, image group by image group
    (BUS-BRA has 1,875 images, too many for one go). ECE and NLL: region of the reference mask dilated by 15 pixels."""
    out = {k: [] for k in ('dice', 'iou', 'sdc')}
    bins = {k: torch.zeros(3, 15, dtype=torch.float64) for k in ('all', 'roi')}
    nll, n_roi = 0.0, 0
    for i in range(0, len(Y), bs):
        G = torch.from_numpy(Y[i : i + bs] > 0).to(DEV)
        P = sum(torch.sigmoid(torch.from_numpy(l[i : i + bs]).to(DEV).float() / 10.0 / T) for l, T in zip(logits, temps))
        P = P / len(logits)
        pred = P > 0.5
        f = lambda a: a.reshape(len(G), -1).float()
        inter, sp, sg = (f(pred) * f(G)).sum(1), f(pred).sum(1), f(G).sum(1)
        out['dice'].append(((2 * inter + 1e-6) / (sp + sg + 1e-6)).cpu().numpy())
        out['iou'].append(((inter + 1e-6) / (sp + sg - inter + 1e-6)).cpu().numpy())
        out['sdc'].append((2 * (f(P) * f(pred)).sum(1) / (f(P).sum(1) + sp + 1e-6)).cpu().numpy())
        roi = F.max_pool2d(G.float()[:, None], (31, 1), stride=1, padding=(15, 0))  # first vertical, then horizontal: faster
        roi = F.max_pool2d(roi, (1, 31), stride=1, padding=(0, 15))[:, 0] > 0.5
        conf, corr = torch.maximum(P, 1 - P), (pred == G)
        for k, c, a in (('all', conf.reshape(-1), corr.reshape(-1)), ('roi', conf[roi], corr[roi])):
            b = torch.clamp(((c - 0.5) * 30).long(), 0, 14)
            for r, w in enumerate((torch.ones_like(c), c, a)):
                bins[k][r] += torch.bincount(b, weights=w.double(), minlength=15).cpu()
        p = P[roi].clamp(1e-6, 1 - 1e-6).double()
        g = G[roi]
        nll -= (torch.log(p[g]).sum() + torch.log(1 - p[~g]).sum()).item()
        n_roi += int(roi.sum())
    out = {k: np.concatenate(v) for k, v in out.items()}
    out['ece'] = {k: float((v[2] - v[1]).abs().sum() / v[0].sum()) for k, v in bins.items()}
    out['nll'] = nll / n_roi
    return out


def draw_patients(groups, seed):
    """Bootstrap that draws whole patients with replacement (as in step 8)."""
    _, inv = np.unique(groups, return_inverse=True)
    idx = [np.flatnonzero(inv == i) for i in range(inv.max() + 1)]
    rng = np.random.RandomState(seed)
    return lambda: np.concatenate([idx[i] for i in rng.randint(0, len(idx), len(idx))])


def aurc_of(conf, dice):
    r = (1 - dice)[np.argsort(-conf, kind='stable')]
    return float((np.cumsum(r) / np.arange(1, len(r) + 1)).mean())


def ci95(v):
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def summary(s, groups):
    d, c = s['dice'], s['sdc']
    draw = draw_patients(groups, 0)
    boot = [(d[i].mean(), c[i].mean() - d[i].mean()) for i in (draw() for _ in range(1000))]
    return dict(
        n=len(d), n_groups=int(len(np.unique(groups))),
        dice=float(d.mean()), dice_ci=ci95([b[0] for b in boot]), iou=float(s['iou'].mean()),
        fail_rate=float((d < 0.5).mean()), ece=s['ece']['all'], ece_gtroi=s['ece']['roi'], nll_gtroi=s['nll'],
        sdc_gap=float(c.mean() - d.mean()), sdc_gap_ci=ci95([b[1] for b in boot]), sdc_mae=float(np.abs(c - d).mean()),
        aurc=aurc_of(c, d), eaurc=aurc_of(c, d) - aurc_of(d, d), spearman=float(stats.spearmanr(c, d)[0]),
    )


def compare(a, b, groups):
    """Paired comparison of two systems on the same images (a minus b), by patient, as in step 8."""
    _, inv = np.unique(groups, return_inverse=True)
    cnt = np.bincount(inv)
    pa, pb = (np.bincount(inv, weights=s['dice']) / cnt for s in (a, b))
    draw = draw_patients(groups, 1)
    R = {k: [] for k in ('dice', 'absgap', 'mae', 'aurc')}
    for _ in range(1000):
        i = draw()
        v = []
        for s in (a, b):
            d, c = s['dice'][i], s['sdc'][i]
            v.append((d.mean(), abs(c.mean() - d.mean()), np.abs(c - d).mean(), aurc_of(c, d)))
        for k, x, y in zip(R, *v):
            R[k].append(x - y)
    res = dict(dice_diff=float(a['dice'].mean() - b['dice'].mean()),
               wilcoxon_p=float(stats.wilcoxon(pa, pb).pvalue) if np.any(pa != pb) else 1.0)
    for k, v in R.items():
        res[f'{k}_diff_boot'], res[f'{k}_diff_ci'] = float(np.mean(v)), ci95(v)
    return res


PAIRS_LODO = [
    ('LoRA|DHO4|HO-TS', 'LoRA|seed-ens4|ID-TS'),
    ('LoRA|DHO4|HO-TS', 'LoRA|seed-ens4|ID-TS+off'),
    ('LoRA|DHO4|HO-TS', 'LoRA|DHO4|ID-TS'),
    ('LoRA|DHO4|HO-TS', 'U-Net|seed-ens4|ID-TS'),
    ('LoRA|seed-ens4|ID-TS', 'U-Net|seed-ens4|ID-TS'),
    ('LoRA|single|ID-TS', 'U-Net|single|ID-TS'),
    ('U-Net|DHO4|HO-TS', 'U-Net|seed-ens4|ID-TS'),
    ('U-Net|DHO4|HO-TS', 'U-Net|seed-ens4|ID-TS+off'),
]


def evaluate_fold(unseen):
    sources = [d for d in ALL_SETS if d != unseen]
    Y, groups = SPL_LODO[unseen]['Y'], SPL_LODO[unseen]['group']
    val_Y = {d: SPL_LODO[d]['Y'][SPL_LODO[d]['val']] for d in sources}
    S, temps, offsets = {}, {}, {}
    for a, lab in ARCHS.items():
        ens = [load_lodo(f'lodo-{unseen}_{a}_all_s{s}', unseen) for s in SEEDS]
        dho = []
        for h in sources:
            tag = f'lodo-{unseen}_{a}_ho-{h}_s0'
            dho.append(load_lodo(LODO_SAME.get(tag, tag), unseen, h))  # two runs are the same as <model>_all_s0
        for m in ens + dho:
            m['T_ID'] = fit_T_lodo([(m['L'][d], val_Y[d]) for d in m['train']])
        for m in dho:
            h = m['held']
            m['T_HO'], m['T_val'], m['T_trainval'] = (
                fit_T_lodo([(m['L'][h][i], SPL_LODO[h]['Y'][i])])
                for i in (part_idx(h, rule[h]) for rule in (HO_PARTS, VAL_ONLY, TRAIN_VAL)))
        temps[lab] = dict(ens=[m['T_ID'] for m in ens],
                          dho={m['held']: {k: m[k] for k in ('T_ID', 'T_HO', 'T_val', 'T_trainval')} for m in dho})

        # constant-offset baseline, as in step 8: gap of the ensemble on the source validation images, plus the mean
        # increase of the gap that the held-out members show on their held-out dataset. No image of the unseen dataset.
        def gap(members, sets):  # sets: list of (dataset, image indices in the stored logits or None, masks)
            s = [score([m['L'][d] if i is None else m['L'][d][i] for m in members], [m['T_ID'] for m in members], y)
                 for d, i, y in sets]
            return float(np.concatenate([x['sdc'] - x['dice'] for x in s]).mean())

        inc = {}
        for m in dho:
            i = part_idx(m['held'], HO_PARTS[m['held']])
            inc[m['held']] = (gap([m], [(m['held'], i, SPL_LODO[m['held']]['Y'][i])])
                              - gap([m], [(d, None, val_Y[d]) for d in m['train']]))
        g_val = gap(ens, [(d, None, val_Y[d]) for d in sources])
        off = g_val + float(np.mean(list(inc.values())))
        offsets[lab] = dict(increase_per_member=inc, gap_on_source_val=g_val, offset=off)

        run = lambda members, T: score([m['L'][unseen] for m in members], T, Y)
        S[f'{lab}|single|none'] = run(ens[:1], [1.0])
        S[f'{lab}|single|ID-TS'] = run(ens[:1], [ens[0]['T_ID']])
        S[f'{lab}|seed-ens4|none'] = run(ens, [1.0] * 4)
        S[f'{lab}|seed-ens4|ID-TS'] = run(ens, [m['T_ID'] for m in ens])
        S[f'{lab}|seed-ens4|ID-TS+off'] = dict(S[f'{lab}|seed-ens4|ID-TS'], sdc=S[f'{lab}|seed-ens4|ID-TS']['sdc'] - off)
        S[f'{lab}|DHO4|none'] = run(dho, [1.0] * 4)
        S[f'{lab}|DHO4|ID-TS'] = run(dho, [m['T_ID'] for m in dho])
        S[f'{lab}|DHO4|HO-TS'] = run(dho, [m['T_HO'] for m in dho])  # the proposed method (with LoRA: DHO-LoRA)
        S[f'{lab}|DHO4|HO-TS (val only)'] = run(dho, [m['T_val'] for m in dho])
        S[f'{lab}|DHO4|HO-TS (train+val)'] = run(dho, [m['T_trainval'] for m in dho])
        del ens, dho
    res = dict(systems={k: summary(s, groups) for k, s in S.items()}, temperatures=temps, offsets=offsets,
               paired={f'{a} vs {b}': compare(S[a], S[b], groups) for a, b in PAIRS_LODO})
    return res, {f'{unseen}|{k}|{m}': s[m].astype(np.float32) for k, s in S.items() for m in ('dice', 'sdc')}


needed = [LODO_SAME.get(t, t) for a in ARCHS for u in ALL_SETS for t in
          [f'lodo-{u}_{a}_all_s{s}' for s in SEEDS] + [f'lodo-{u}_{a}_ho-{h}_s0' for h in ALL_SETS if h != u]]
missing = [t for t in needed if not os.path.exists(f'{EXP}/runs/{t}/done.json')]
assert not missing, f'these runs are not finished: {missing}'
print(f'all {len(set(needed))} runs found, device: {DEV}', flush=True)

LODO = dict(rule='temperature of a held-out member: validation part of the held-out dataset; BUS-UCLM: training and validation part',
            folds={}, mean={})
IMAGES, t0 = {}, time.time()
for unseen in ALL_SETS:
    LODO['folds'][unseen], per_image = evaluate_fold(unseen)
    IMAGES.update(per_image)
    print(f'\nUnseen dataset: {unseen} ({(time.time() - t0) / 60:.0f} min)\n{"":32s}  Dice %     gap    ECE   AURC')
    for k, r in LODO['folds'][unseen]['systems'].items():
        print(f"{k:32s}  {100 * r['dice']:6.1f}  {r['sdc_gap']:+.3f}  {r['ece_gtroi']:.3f}  {r['aurc']:.3f}", flush=True)

names = list(LODO['folds'][ALL_SETS[0]]['systems'])
for k in names:
    rs = [LODO['folds'][u]['systems'][k] for u in ALL_SETS]
    LODO['mean'][k] = {m: float(np.mean([r[m] for r in rs])) for m in ('dice', 'iou', 'ece_gtroi', 'nll_gtroi', 'sdc_mae', 'aurc')}
    LODO['mean'][k]['abs_gap'] = float(np.mean([abs(r['sdc_gap']) for r in rs]))  # size of the gap, so + and - do not cancel
print(f'\nMean over the five unseen datasets\n{"":32s}  Dice %   |gap|    ECE   AURC')
for k, r in LODO['mean'].items():
    print(f"{k:32s}  {100 * r['dice']:6.1f}   {r['abs_gap']:.3f}  {r['ece_gtroi']:.3f}  {r['aurc']:.3f}")
print('\nOn how many of the five unseen datasets is the confidence gap of DHO smaller?')
for lab in ARCHS.values():
    for other in (f'{lab}|seed-ens4|ID-TS', f'{lab}|seed-ens4|ID-TS+off'):
        g = lambda u, k: abs(LODO['folds'][u]['systems'][k]['sdc_gap'])
        print(f"{lab}: {sum(g(u, f'{lab}|DHO4|HO-TS') < g(u, other) for u in ALL_SETS)} of 5 against {other}")


def round4(o):
    if isinstance(o, dict):
        return {k: round4(v) for k, v in o.items()}
    if isinstance(o, list):
        return [round4(v) for v in o]
    return round(o, 4) if isinstance(o, float) else o


json.dump(round4(LODO), open(EXP + '/results_lodo.json', 'w'))
np.savez_compressed('/content/results_lodo_images.npz', **IMAGES)
shutil.copy('/content/results_lodo_images.npz', EXP + '/results_lodo_images.npz')
print(f'\nLODO EVALUATION FINISHED in {(time.time() - t0) / 60:.0f} minutes, saved in experiments/results_lodo.json')
