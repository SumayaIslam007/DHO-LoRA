# STEP 9f: three extra analyses without any training. I run only this cell (T4 GPU, about 20-30 minutes).
#   A. Boundary accuracy: HD95 and ASSD (in pixels at 352 x 352) for the main systems.
#   B. False positives on the 419 lesion-free BUS-UCLM images: a simple post-processing whose thresholds come only
#      from the source validation images (no image of BUS-UCLM or BrEaST is used to choose them).
#   C. Near-duplicates in BUS-UC: 4 test images have a near-copy in the training part (found on the 32 x 32 thumbnails,
#      correlation > 0.90, checked by eye). The in-distribution results are computed again without them.
# Nothing old is changed; the results go to experiments/results_extra.json.
import json
from google.colab import drive
drive.mount('/content/drive')

if 'SYS' not in globals():  # new session: steps 1 to 6 (definitions and data) and step 8a/8b (runs, temperatures, systems)
    notebook = json.load(open('/content/drive/MyDrive/Colab Notebooks/Fill Q journal materials.ipynb'))
    step = ''
    for cell in notebook['cells']:
        text = ''.join(cell['source'])
        if cell['cell_type'] == 'markdown' and text.startswith(('#', '**8')):
            step = text.split('\n')[0]
        elif cell['cell_type'] == 'code' and (step.startswith(tuple(f'## Step {n}.' for n in range(1, 7)))
                                              or step.startswith(('## Step 8.', '**8b.'))):
            print(step, flush=True)
            text = '\n'.join(l for l in text.split('\n') if not l.startswith('assert DEV'))
            exec(text, globals())

import cv2
from scipy import ndimage, stats

MAIN = ['U-Net|single|ID-TS', 'U-Net|seed-ens3|ID-TS', 'LoRA|single|ID-TS', 'LoRA|seed-ens3|ID-TS', 'LoRA|DHO3|HO-TS']
MAIN = [k for k in MAIN if k in SYS]
VAL_KEYS = [f'{d}__val' for d in SOURCES]
DIAG = float(np.hypot(RES, RES))  # distance given to an image with an empty prediction
EXTRA = dict(note='distances in pixels at 352 x 352; an empty prediction counts as the image diagonal', systems=MAIN)


def probs(members, keys):
    return torch.stack(member_probs(members, keys)).mean(0).cpu().numpy()


def gt(keys):
    return cat_keys(GT, keys).cpu().numpy()


def dice_of(p, g):
    f = lambda a: a.reshape(len(a), -1).astype(np.float32)
    return (2 * (f(p) * f(g)).sum(1) + 1e-6) / (f(p).sum(1) + f(g).sum(1) + 1e-6)


# ------------------------------------------------------------------ A. boundary accuracy
def surface(m):
    return m & ~ndimage.binary_erosion(m)


def hd95_assd(p, g):
    if not p.any():
        return DIAG, DIAG
    sp, sg = surface(p), surface(g)
    dp = ndimage.distance_transform_edt(~sg)[sp]  # from the predicted border to the true border
    dg = ndimage.distance_transform_edt(~sp)[sg]  # and back
    return max(np.percentile(dp, 95), np.percentile(dg, 95)), (dp.sum() + dg.sum()) / (len(dp) + len(dg))


def cluster_sampler(groups, seed):  # the same patient bootstrap as in step 8c
    _, inv = np.unique(groups, return_inverse=True)
    idx = [np.flatnonzero(inv == i) for i in range(inv.max() + 1)]
    rng = np.random.RandomState(seed)
    return lambda: np.concatenate([idx[i] for i in rng.randint(0, len(idx), len(idx))])


def per_patient(v, groups):
    _, inv = np.unique(groups, return_inverse=True)
    return np.bincount(inv, weights=v) / np.bincount(inv)


BOUND, KEEP_HD = {}, {}
t0 = time.time()
for name in MAIN:
    BOUND[name] = {}
    for ev, keys in EVAL.items():
        P, G = probs(SYS[name], keys), gt(keys)
        r = np.array([hd95_assd(p, g) for p, g in zip(P > 0.5, G)])
        KEEP_HD[(name, ev)] = r
        draw = cluster_sampler(GROUPS[ev], 0)
        bs = [r[i, 0].mean() for i in (draw() for _ in range(1000))]
        BOUND[name][ev] = dict(hd95_mean=float(r[:, 0].mean()), hd95_mean_ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                               hd95_median=float(np.median(r[:, 0])), assd_mean=float(r[:, 1].mean()),
                               assd_median=float(np.median(r[:, 1])), empty=int((~(P > 0.5).reshape(len(P), -1).any(1)).sum()))
    print(f'{name:24s} ' + ' | '.join(f"{ev}: HD95 {BOUND[name][ev]['hd95_mean']:5.1f} (median {BOUND[name][ev]['hd95_median']:4.1f}) "
                                       f"ASSD {BOUND[name][ev]['assd_mean']:4.1f}" for ev in EVAL), f'{(time.time() - t0) / 60:.0f} min', flush=True)
EXTRA['boundary'] = BOUND
EXTRA['boundary_paired'] = {}
for a, b in (('LoRA|single|ID-TS', 'U-Net|single|ID-TS'), ('LoRA|seed-ens3|ID-TS', 'U-Net|seed-ens3|ID-TS'),
             ('LoRA|DHO3|HO-TS', 'LoRA|seed-ens3|ID-TS')):
    if a in BOUND and b in BOUND:
        EXTRA['boundary_paired'][f'{a} vs {b}'] = {
            ev: dict(hd95_diff=float(KEEP_HD[(a, ev)][:, 0].mean() - KEEP_HD[(b, ev)][:, 0].mean()),
                     wilcoxon_p=float(stats.wilcoxon(per_patient(KEEP_HD[(a, ev)][:, 0], GROUPS[ev]),
                                                     per_patient(KEEP_HD[(b, ev)][:, 0], GROUPS[ev])).pvalue))
            for ev in EVAL}


# ------------------------------------------------------------------ B. false positives on lesion-free images
def largest(P):
    """Largest connected region of every predicted mask, with its area and mean probability."""
    out, area, conf = np.zeros(P.shape, bool), np.zeros(len(P)), np.zeros(len(P))
    for i, p in enumerate(P):
        n, lab, st, _ = cv2.connectedComponentsWithStats((p > 0.5).astype(np.uint8), connectivity=8)
        if n > 1:
            j = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
            out[i] = lab == j
            area[i], conf[i] = st[j, cv2.CC_STAT_AREA], p[out[i]].mean()
    return out, area, conf


RULES = ['none', 'largest region', 'largest region + min. area', 'largest region + min. area + min. confidence']


def apply(P, rule, a_min, c_min):
    if rule == 'none':
        return P > 0.5
    m, area, conf = largest(P)
    drop = np.zeros(len(P), bool)
    if 'area' in rule:
        drop |= area < a_min
    if 'confidence' in rule:
        drop |= conf < c_min
    m[drop] = False
    return m


FP = {}
for name in MAIN:
    _, va, vc = largest(probs(SYS[name], VAL_KEYS))  # thresholds from the source validation images only
    a_min, c_min = float(np.percentile(va, 1)), float(np.percentile(vc, 1))
    Pn = probs(SYS[name], ['BUS-UCLM__normal'])
    PG = {ev: (probs(SYS[name], keys), gt(keys)) for ev, keys in EVAL.items()}
    FP[name] = dict(area_min_px=a_min, conf_min=c_min, rules={})
    for rule in RULES:
        m = apply(Pn, rule, a_min, c_min)
        frac = m.reshape(len(m), -1).mean(1)
        R = dict(normal_fp_rate=float((frac > 0.005).mean()), normal_any=float((frac > 0).mean()))
        for ev, (P, G) in PG.items():
            q = apply(P, rule, a_min, c_min)
            R[f'{ev}_dice'] = float(dice_of(q, G).mean())
            R[f'{ev}_missed'] = float((~q.reshape(len(q), -1).any(1)).mean())  # lesion images left without a lesion
        FP[name]['rules'][rule] = R
    print(f'\n{name}: thresholds from source validation: area {a_min:.0f} px, mean probability {c_min:.3f}')
    for rule, R in FP[name]['rules'].items():
        print(f"  {rule:46s} false positives {100 * R['normal_fp_rate']:5.1f}%  | "
              + ' | '.join(f"{ev}: Dice {100 * R[f'{ev}_dice']:.1f}, missed {100 * R[f'{ev}_missed']:.1f}%" for ev in EVAL), flush=True)
    del PG, Pn
EXTRA['false_positives'] = FP

# ------------------------------------------------------------------ C. near-duplicates in BUS-UC
DUP_TEST = ['Malignant_00420.png', 'Malignant_00154.png', 'Malignant_00224.png', 'Malignant_00351.png']
test_ids = SPL['BUS-UC']['ids'][SPL['BUS-UC']['test']]
assert all(d in set(test_ids) for d in DUP_TEST), 'the split is not the one of the paper'
keep_uc = ~np.isin(test_ids, DUP_TEST)
LEAK = dict(removed=DUP_TEST, systems={})
print(f'\nBUS-UC test images: {len(test_ids)}, without near-duplicates: {int(keep_uc.sum())}')
for name in MAIN:
    s, d = img_scores(SYS[name], ['BUS-UC__test'])
    s_all, d_all = img_scores(SYS[name], EVAL['ID'])
    keep_id = np.concatenate([np.ones(len(SPL[x]['test']), bool) if x != 'BUS-UC' else keep_uc for x in SOURCES])
    LEAK['systems'][name] = dict(
        bus_uc_dice_all=float(d.mean()), bus_uc_dice_clean=float(d[keep_uc].mean()),
        id_dice_all=float(d_all.mean()), id_dice_clean=float(d_all[keep_id].mean()),
        id_gap_all=float(s_all.mean() - d_all.mean()), id_gap_clean=float(s_all[keep_id].mean() - d_all[keep_id].mean()),
        dice_of_removed=[float(x) for x in d[~keep_uc]])
    r = LEAK['systems'][name]
    print(f"{name:24s} BUS-UC Dice {100 * r['bus_uc_dice_all']:.1f} -> {100 * r['bus_uc_dice_clean']:.1f} | "
          f"in-distribution Dice {100 * r['id_dice_all']:.1f} -> {100 * r['id_dice_clean']:.1f}, "
          f"gap {r['id_gap_all']:+.3f} -> {r['id_gap_clean']:+.3f}")
EXTRA['bus_uc_duplicates'] = LEAK


def rnd(o):
    if isinstance(o, float):
        return round(o, 4)
    if isinstance(o, dict):
        return {k: rnd(v) for k, v in o.items()}
    if isinstance(o, list):
        return [rnd(v) for v in o]
    return o


json.dump(rnd(EXTRA), open(EXP + '/results_extra.json', 'w'), indent=1)
print(f'\nEXTRA ANALYSES FINISHED in {(time.time() - t0) / 60:.0f} minutes, saved in experiments/results_extra.json')
