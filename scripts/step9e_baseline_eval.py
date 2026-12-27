# STEP 9e: evaluation of the two extra baselines (tuned full fine-tuning and nnU-Net). No training and no GPU needed.
# The old results.json is not changed; the new results go to experiments/results_baselines.json.
import json, os
from google.colab import drive
if not os.path.isdir('/content/drive/MyDrive'):
    drive.mount('/content/drive')

if 'SPL' not in globals() or 'save_checkpoint' not in globals():  # new session: run steps 1 to 6 first (definitions and data only)
    notebook = json.load(open('/content/drive/MyDrive/Colab Notebooks/Fill Q journal materials.ipynb'))
    step = ''
    for cell in notebook['cells']:
        text = ''.join(cell['source'])
        if cell['cell_type'] == 'markdown' and text.startswith('#'):
            step = text.split('\n')[0]
        elif cell['cell_type'] == 'code' and step.startswith(tuple(f'## Step {n}.' for n in range(1, 7))):
            print(step, flush=True)
            text = '\n'.join(l for l in text.split('\n') if not l.startswith('assert DEV'))
            exec(text, globals())

import shutil
BASE = EXP + '/runs_baselines'  # own folder: the runs and results of the main experiment are not touched
os.makedirs(BASE, exist_ok=True)
from scipy import stats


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


def round4(o):
    if isinstance(o, dict):
        return {k: round4(v) for k, v in o.items()}
    if isinstance(o, list):
        return [round4(v) for v in o]
    return round(o, 4) if isinstance(o, float) else o


def load_run(folder, tag):
    shutil.copyfile(f'{EXP}/{folder}/{tag}/preds.npz', '/content/_base.npz')
    with np.load('/content/_base.npz') as z:
        L = {k: z[k] for k in z.files if not k.endswith('__mc')}
    T_ID = fit_T_lodo([(L[f'{d}__val'], val_Y[d]) for d in json.load(open(f'{EXP}/{folder}/{tag}/done.json'))['train_sets']])
    return dict(tag=tag, L=L, T_ID=T_ID)


choice = json.load(open(BASE + '/full_choice.json'))
FULL_TAGS = [f"full-{choice['chosen']}_all_s{s}" for s in range(3)]
missing = [t for t in FULL_TAGS if not os.path.exists(f'{BASE}/{t}/done.json')]
assert not missing, f'these runs are not finished: {missing}'
# nnU-Net (step 9d) is optional: without it the cell evaluates full fine-tuning only. When 9d is finished later,
# I run this cell again and the nnU-Net rows are added (results_baselines.json is simply written again).
HAVE_NN = os.path.exists(f'{BASE}/nnunet_all_s0/done.json')
print('nnU-Net found' if HAVE_NN else 'nnU-Net (step 9d) is not finished yet: only full fine-tuning is evaluated', flush=True)
val_Y = {d: SPL[d]['Y'][SPL[d]['val']] for d in SOURCES}
test_Y = {'ID': np.concatenate([SPL[d]['Y'][SPL[d]['test']] for d in SOURCES]), **{d: SPL[d]['Y'] for d in TARGETS}}
groups = {'ID': np.concatenate([np.char.add(d + '/', SPL[d]['group'][SPL[d]['test']].astype(str)) for d in SOURCES]),
          **{d: SPL[d]['group'] for d in TARGETS}}


def logits(m, e):
    return np.concatenate([m['L'][f'{d}__test'] for d in SOURCES]) if e == 'ID' else m['L'][f'{e}__all']


lora, unet = ([load_run('runs', f'{a}_all_s{s}') for s in range(3)] for a in ('lora', 'unet'))
dho = [load_run('runs', f'lora_ho-{h}_s0') for h in SOURCES]
for h, m in zip(SOURCES, dho):
    m['T_HO'] = fit_T_lodo([(m['L'][f'{h}__val'], val_Y[h])])
full = [load_run('runs_baselines', t) for t in FULL_TAGS]
nnu = load_run('runs_baselines', 'nnunet_all_s0') if HAVE_NN else None

SYSTEMS = {}
for lab, m in (('U-Net', unet[0]), ('nnU-Net', nnu), ('Full FT', full[0]), ('LoRA', lora[0])):
    if m is None:
        continue
    SYSTEMS[f'{lab}|single|none'] = ([m], [1.0])
    SYSTEMS[f'{lab}|single|ID-TS'] = ([m], [m['T_ID']])
for lab, ms in (('Full FT', full), ('LoRA', lora)):
    SYSTEMS[f'{lab}|seed-ens3|ID-TS'] = (ms, [m['T_ID'] for m in ms])
SYSTEMS['LoRA|DHO3|HO-TS'] = (dho, [m['T_HO'] for m in dho])
PAIRS_BASE = [('LoRA|single|ID-TS', 'Full FT|single|ID-TS'), ('LoRA|single|ID-TS', 'nnU-Net|single|ID-TS'),
              ('LoRA|seed-ens3|ID-TS', 'Full FT|seed-ens3|ID-TS'),
              ('LoRA|DHO3|HO-TS', 'Full FT|seed-ens3|ID-TS'), ('LoRA|DHO3|HO-TS', 'nnU-Net|single|ID-TS')]
PAIRS_BASE = [(a, b) for a, b in PAIRS_BASE if a in SYSTEMS and b in SYSTEMS]  # without nnU-Net its pairs are left out
NEW = full + ([nnu] if HAVE_NN else [])

BASES = dict(choice=choice, systems={k: {} for k in SYSTEMS}, paired={}, seeds={}, normal_fp_rate={},
             nnunet_included=HAVE_NN, temperatures={m['tag']: m['T_ID'] for m in NEW})
for e in test_Y:
    S = {k: score([logits(m, e) for m in ms], T, test_Y[e]) for k, (ms, T) in SYSTEMS.items()}
    print(f'\n{e}\n{"":26s}  Dice %     gap    ECE   AURC')
    for k, s in S.items():
        r = BASES['systems'][k][e] = summary(s, groups[e])
        print(f"{k:26s}  {100 * r['dice']:6.1f}  {r['sdc_gap']:+.3f}  {r['ece_gtroi']:.3f}  {r['aurc']:.3f}", flush=True)
    for a, b in PAIRS_BASE:
        BASES['paired'].setdefault(f'{a} vs {b}', {})[e] = compare(S[a], S[b], groups[e])
    for lab, ms in (('Full FT', full), ('LoRA', lora), ('U-Net', unet)):
        BASES['seeds'].setdefault(lab, {})[e] = [float(dice_np(logits(m, e) > 0, test_Y[e] > 0).mean()) for m in ms]
for m in NEW:  # share of lesion-free images on which more than 0.5 % of the pixels are marked
    n = m['L']['BUS-UCLM__normal']
    BASES['normal_fp_rate'][m['tag']] = float(((n > 0).reshape(len(n), -1).mean(1) > 0.005).mean())

# check: the models of the main experiment must give the numbers that are already in the paper
old = json.load(open(EXP + '/results.json'))['systems']
for k in ('U-Net|single|none', 'LoRA|single|none', 'LoRA|single|ID-TS', 'LoRA|seed-ens3|ID-TS', 'LoRA|DHO3|HO-TS'):
    for e in test_Y:
        for m in ('dice', 'sdc_gap'):
            new, was = BASES['systems'][k][e][m], old[k][e][m]
            assert abs(new - was) < 0.002, f'{k} {e} {m}: {new:.4f}, in the paper {was:.4f}'
print('\ncheck passed: the old models give the same numbers as in results.json')
json.dump(round4(BASES), open(EXP + '/results_baselines.json', 'w'))
print('BASELINE EVALUATION FINISHED, saved in experiments/results_baselines.json')
