# STEP 9c: full fine-tuning of DINOv2 with a proper search of the learning rate (baseline). Needs the T4 GPU.
# After a disconnect I run only this cell again: finished runs are skipped, an interrupted run continues.
# The first try (full_all_s0) used one low rate (3e-5) for the encoder and the new decoder, so the decoder learned too
# little. Here the decoder gets the same rate as in the LoRA model (5e-4) and four settings are tried for the encoder.
# The setting is chosen ONLY by the Dice on the validation images of the source datasets. This cell never prints a
# result of BUS-UCLM or BrEaST, so the choice cannot be influenced by them.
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
assert DEV == 'cuda', 'Switch to a GPU: Runtime > Change runtime type > T4 GPU'
# encoder learning rate, layer decay (below 1: earlier layers learn more slowly)
FULL_GRID = {'lr1e-5': (1e-5, 1.0), 'lr3e-5': (3e-5, 1.0), 'lr3e-5-ld0.8': (3e-5, 0.8), 'lr1e-4-ld0.8': (1e-4, 0.8)}
FULL_EPOCHS = EPOCHS['vit_full']  # 16, as for LoRA
DEC_LR = 5e-4


def full_groups(model, enc_lr, decay):
    """Parameter groups: one per encoder layer, and one for the decoder."""
    depth, groups = len(model.enc.blocks), {}
    for n, p in model.named_parameters():
        if not n.startswith('enc.'):
            lr = DEC_LR
        else:
            n = n[4:]
            layer = int(n.split('.')[1]) + 1 if n.startswith('blocks.') else depth + 1 if n.startswith('norm.') else 0
            lr = enc_lr * decay ** (depth + 1 - layer)
        groups.setdefault(lr, []).append(p)
    return [dict(params=p, lr=lr) for lr, p in groups.items()]


def train_full(name, seed, bs=16):
    """The training loop of step 6 with the learning rates above and gradient clipping (usual for full fine-tuning)."""
    enc_lr, decay = FULL_GRID[name]
    tag = f'full-{name}_all_s{seed}'
    out = f'{BASE}/{tag}'
    if os.path.exists(out + '/done.json'):
        return json.load(open(out + '/done.json'))
    free = shutil.disk_usage('/content/drive/MyDrive').free / 1e9
    assert free > 4, f'only {free:.1f} GB free on Google Drive; saving this model needs about 4 GB'
    os.makedirs(out, exist_ok=True)
    seed_all(seed)
    t0 = time.time()
    part = lambda k, p: np.concatenate([SPL[d][k][SPL[d][p]] for d in SOURCES])
    Xva, Yva = part('X', 'val'), part('Y', 'val')
    model = build('vit_full').to(DEV)
    groups = full_groups(model, enc_lr, decay)
    opt = torch.optim.AdamW(groups, weight_decay=1e-4)
    dl = torch.utils.data.DataLoader(DS(part('X', 'train'), part('Y', 'train'), True), batch_size=bs, shuffle=True,
                                     num_workers=2, drop_last=True, persistent_workers=True)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[g['lr'] for g in groups],
                                                total_steps=FULL_EPOCHS * len(dl), pct_start=0.1)
    scaler = torch.amp.GradScaler(DEV, enabled=DEV == 'cuda')
    best, best_weights, log, first = -1, None, [], 0
    state = load_checkpoint(tag)
    if state is not None:
        model.load_state_dict(state['model'])
        opt.load_state_dict(state['opt'])
        sched.load_state_dict(state['sched'])
        scaler.load_state_dict(state['scaler'])
        best, best_weights, log, first = state['best'], state['best_weights'], state['log'], state['ep'] + 1
        t0 -= state['seconds']
        random.setstate(state['rng'][0])
        np.random.set_state(state['rng'][1])
        torch.set_rng_state(state['rng'][2])
        if DEV == 'cuda':
            torch.cuda.set_rng_state_all(state['rng'][3])
        print(f'{tag} continues after epoch {first - 1}', flush=True)
        del state
    for ep in range(first, FULL_EPOCHS):
        model.train()
        te, tl = time.time(), 0
        for x, y in dl:
            x, y = x.to(DEV), y.to(DEV)
            with torch.autocast(DEV, dtype=torch.float16, enabled=DEV == 'cuda'):
                lg = model(norm(x))
            lg = lg.float()
            loss = F.binary_cross_entropy_with_logits(lg, y) + dice_loss(lg, y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            tl += loss.item()
        va = float(dice_np(predict(model, Xva) > 0, Yva > 0).mean())
        log.append(dict(ep=ep, loss=tl / len(dl), val_dice=va, sec=time.time() - te))
        print(f'{tag} ep{ep} loss {tl / len(dl):.4f} val_dice {va:.4f} {time.time() - te:.0f}s', flush=True)
        if va > best:
            best, best_weights = va, weights_of(model, 'vit_full')
        if (ep + 1) % SAVE_EVERY == 0 and ep < FULL_EPOCHS - 1:
            save_checkpoint(dict(
                tag=tag, ep=ep, model=weights_of(model, 'vit_full'), opt=opt.state_dict(), sched=sched.state_dict(),
                scaler=scaler.state_dict(), best=best, best_weights=best_weights, log=log, seconds=time.time() - t0,
                rng=(random.getstate(), np.random.get_state(), torch.get_rng_state(), torch.cuda.get_rng_state_all())))
    model.load_state_dict(best_weights)
    q = lambda a: np.clip(np.round(a.astype(np.float32) * 10), -127, 127).astype(np.int8)  # 0.1 steps, as in step 6
    preds = {f'{d}__{p}': q(predict(model, SPL[d]['X'][SPL[d][p]])) for d in SOURCES for p in ('val', 'test')}
    preds.update({f'{d}__all': q(predict(model, SPL[d]['X'])) for d in TARGETS})
    preds['BUS-UCLM__normal'] = q(predict(model, SPL['BUS-UCLM']['X_normal']))
    np.savez_compressed('/content/_preds.npz', **preds)
    torch.save({k: v.half() if v.is_floating_point() else v for k, v in best_weights.items()}, '/content/_best.pt')
    for local, file in (('/content/_preds.npz', 'preds.npz'), ('/content/_best.pt', 'weights_fp16.pt')):
        shutil.copyfile(local, f'{out}/{file}')
    info = dict(tag=tag, arch='vit_full', train_sets=SOURCES, seed=seed, epochs=FULL_EPOCHS, encoder_lr=enc_lr,
                layer_decay=decay, decoder_lr=DEC_LR, best_val_dice=best, best_epoch=int(np.argmax([l['val_dice'] for l in log])),
                trainable_params=n_params(model)[0], minutes=(time.time() - t0) / 60, log=log)
    json.dump(info, open(out + '/done.json', 'w'))
    remove_checkpoints()
    del model, opt
    torch.cuda.empty_cache()
    return info


print('\nPart 1: four settings, seed 0')
tried = {}
for name in FULL_GRID:
    tried[name] = train_full(name, 0)
    print(f"{name}: best validation Dice {tried[name]['best_val_dice']:.4f} (epoch {tried[name]['best_epoch']}), "
          f"{tried[name]['minutes']:.0f} minutes", flush=True)
chosen = max(tried, key=lambda k: tried[k]['best_val_dice'])
json.dump(dict(chosen=chosen, rule='highest Dice on the source validation images, seed 0',
               val_dice={k: v['best_val_dice'] for k, v in tried.items()}), open(BASE + '/full_choice.json', 'w'))
print(f'\nChosen setting: {chosen}. Part 2: the same setting with seeds 1 and 2')
for s in (1, 2):
    info = train_full(chosen, s)
    print(f"seed {s}: best validation Dice {info['best_val_dice']:.4f}, {info['minutes']:.0f} minutes", flush=True)
print('\nFULL FINE-TUNING: ALL 6 RUNS FINISHED')
