# STEP 9d: nnU-Net (baseline), the official package. Needs the T4 GPU.
# After a disconnect I run only this cell again: the training continues after the last saved epoch (every 5 epochs).
# nnU-Net configures itself (network, patch size, batch size, augmentation). It gets the same images (352 x 352), the same
# training images and the same validation images as the other models. No image of BUS-UCLM or BrEaST is used for training.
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
import sys
NN_EPOCHS = 100  # of 250 steps each = 25,000 steps, about five times as many as my U-Net. (nnU-Net's own default is 1000 epochs.)
NN_VERSION = '2.9.0'  # the version this cell was tested with
NN = '/content/nnunet'
NN_OUT = f'{BASE}/nnunet_all_s0'
NN_NAME = 'Dataset501_BUS'
# Colab's own PyTorch is kept. nnU-Net asks for an old timm that does not work with new PyTorch versions (and would also
# break the U-Net package), so a newer timm is installed afterwards; the network used here does not need timm.
pip = [sys.executable, '-m', 'pip', 'install', '-q']
open('/content/keep.txt', 'w').write(f"torch=={torch.__version__.split('+')[0]}\n")
subprocess.run(pip + [f'nnunetv2=={NN_VERSION}', 'batchgeneratorsv2==0.3.10', 'dynamic_network_architectures==0.4.4',
                      '-c', '/content/keep.txt'], check=True)
subprocess.run(pip + ['--no-deps', 'timm==1.0.32'], check=True)

NN_SCRIPT = r"""
import os, sys, json, shutil, time
import numpy as np
import torch
from os.path import join, exists
NAME, PLANS, TRAINER = 'Dataset501_BUS', 'nnUNetResEncUNetMPlans', 'nnUNetTrainer_BUS'

def prepare():
    from nnunetv2.experiment_planning.plan_and_preprocess_api import extract_fingerprints, plan_experiments, preprocess
    extract_fingerprints([501], num_processes=2, check_dataset_integrity=True)
    plan_experiments([501], 'nnUNetPlannerResEncM')
    preprocess([501], PLANS, ('2d',), (2,))

def train():
    from nnunetv2.run.run_training import get_trainer_from_args, maybe_load_checkpoint
    torch.manual_seed(0); np.random.seed(0)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    t = get_trainer_from_args('501', '2d', 0, TRAINER, PLANS, continue_training=True, device=device)
    maybe_load_checkpoint(t, True, False)
    c = t.configuration_manager
    print(f'CONFIG patch {c.patch_size} batch {c.batch_size} starts at epoch {t.current_epoch} of {t.num_epochs}', flush=True)
    t.run_training()

def predict():
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    p = nnUNetPredictor(device=device, allow_tqdm=False)  # default settings, so with mirroring at test time
    p.initialize_from_trained_model_folder(join(os.environ['nnUNet_results'], NAME, f'{TRAINER}__{PLANS}__2d'), (0,))
    out = {}
    with np.load(join(os.environ['NN_WORK'], 'to_predict.npz')) as z:
        for key in z.files:
            X, t0 = z[key], time.time()
            L = np.zeros(X.shape, np.int8)
            for i, x in enumerate(X):
                seg, prob = p.predict_single_npy_array(x[None, None].astype(np.float32), {'spacing': (999, 1, 1)},
                                                       None, None, True)
                prob = np.clip(prob[:, 0].astype(np.float64), 1e-9, 1)
                lg = np.log(prob[1]) - np.log(prob[0])  # lesion against background, as for the other models
                L[i] = np.clip(np.round(lg * 10), -127, 127)
                assert ((lg > 0) == (seg[0] > 0)).mean() > 0.9999, 'probabilities and mask do not agree'
            out[key] = L
            print(f'PREDICTED {key} {len(X)} images {time.time() - t0:.0f}s', flush=True)
    np.savez_compressed(join(os.environ['NN_WORK'], 'preds.npz'), **out)
    n = sum(v.numel() for v in p.network.parameters())
    json.dump(dict(params=n), open(join(os.environ['NN_WORK'], 'info.json'), 'w'))

if __name__ == '__main__':
    {'prepare': prepare, 'train': train, 'predict': predict}[sys.argv[1]]()
"""

NN_TRAINER = r"""
import os, shutil
import torch
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer

class nnUNetTrainer_BUS(nnUNetTrainer):
    '''The standard trainer with fewer epochs. Every 5 epochs the training state is copied to Google Drive.'''
    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = int(os.environ['NN_EPOCHS'])
        self.num_iterations_per_epoch = int(os.environ.get('NN_ITERS', 250))
        self.num_val_iterations_per_epoch = int(os.environ.get('NN_VAL_ITERS', 50))
        self.save_every = 5

    def _maybe_save_checkpoint_best(self):
        pass  # nnU-Net predicts with the final weights; saving the best ones too would only cost time

    def save_checkpoint(self, filename):
        super().save_checkpoint(filename)
        target = os.path.join(os.environ['NN_BACKUP'], os.path.basename(filename))
        shutil.copyfile(filename, target + '.tmp')  # first a temporary file: a disconnect cannot damage the old one
        os.replace(target + '.tmp', target)
        print('SAVED on Drive after epoch', self.current_epoch, flush=True)
"""


def nn_call(what):
    """Runs one part of the script and shows the important lines. The complete output goes to nnunet_<part>.log on Drive."""
    last = []
    with open(f'{NN_OUT}/nnunet_{what}.log', 'a', encoding='utf-8') as full_log:
        p = subprocess.Popen([sys.executable, '-u', f'{NN}/nn_run.py', what], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, encoding='utf-8', errors='replace', env=dict(os.environ, PYTHONIOENCODING='utf-8'))
        for line in p.stdout:
            full_log.write(line)
            last = (last + [line])[-40:]
            if any(k in line for k in ('CONFIG', 'Epoch ', 'Pseudo dice', 'SAVED', 'PREDICTED', 'Training done')):
                print(line.rstrip(), flush=True)
    assert p.wait() == 0, f'nnU-Net stopped with an error in the part "{what}":\n' + ''.join(last)


def nn_dataset():
    """Writes the images as PNG files in the nnU-Net format, and my own training / validation split."""
    raw = f'{NN}/raw/{NN_NAME}'
    for f in ('imagesTr', 'labelsTr'):
        os.makedirs(f'{raw}/{f}', exist_ok=True)
    split = dict(train=[], val=[])
    for d in SOURCES:
        for part in split:
            for i in SPL[d][part]:
                case = f'{d}_{i:04d}'
                cv2.imwrite(f'{raw}/imagesTr/{case}_0000.png', SPL[d]['X'][i])
                cv2.imwrite(f'{raw}/labelsTr/{case}.png', (SPL[d]['Y'][i] > 0).astype(np.uint8))
                split[part].append(case)
    json.dump(dict(channel_names={'0': 'ultrasound'}, labels=dict(background=0, lesion=1), file_ending='.png',
                   numTraining=len(split['train']) + len(split['val'])), open(raw + '/dataset.json', 'w'))
    print({k: len(v) for k, v in split.items()}, flush=True)
    nn_call('prepare')
    json.dump([split], open(f'{NN}/preprocessed/{NN_NAME}/splits_final.json', 'w'))


if os.path.exists(NN_OUT + '/done.json'):
    print('nnU-Net is already finished')
else:
    for f in ('raw', 'preprocessed', 'results', 'trainer'):
        os.makedirs(f'{NN}/{f}', exist_ok=True)
    os.makedirs(NN_OUT, exist_ok=True)
    os.environ.update(nnUNet_raw=NN + '/raw', nnUNet_preprocessed=NN + '/preprocessed', nnUNet_results=NN + '/results',
                      nnUNet_extTrainer=NN + '/trainer', NN_WORK=NN, NN_BACKUP=NN_OUT, NN_EPOCHS=str(NN_EPOCHS),
                      nnUNet_n_proc_DA=str(os.cpu_count()), nnUNet_compile='f')
    open(NN + '/nn_run.py', 'w').write(NN_SCRIPT)
    open(NN + '/trainer/nnUNetTrainer_BUS.py', 'w').write(NN_TRAINER)
    if not os.path.exists(f'{NN}/preprocessed/{NN_NAME}/splits_final.json'):
        nn_dataset()
    # the saved training state of an earlier session comes back from Drive
    fold = f'{NN}/results/{NN_NAME}/nnUNetTrainer_BUS__nnUNetResEncUNetMPlans__2d/fold_0'
    os.makedirs(fold, exist_ok=True)
    for f in ('checkpoint_latest.safetensors', 'checkpoint_final.safetensors'):
        if os.path.exists(f'{NN_OUT}/{f}') and not os.path.exists(f'{fold}/{f}'):
            shutil.copyfile(f'{NN_OUT}/{f}', f'{fold}/{f}')
            print(f, 'restored from Drive')
    if not os.path.exists(fold + '/checkpoint_final.safetensors'):
        nn_call('train')
    X = {f'{d}__{p}': SPL[d]['X'][SPL[d][p]] for d in SOURCES for p in ('val', 'test')}
    X.update({f'{d}__all': SPL[d]['X'] for d in TARGETS})
    X['BUS-UCLM__normal'] = SPL['BUS-UCLM']['X_normal']
    np.savez(NN + '/to_predict.npz', **X)
    nn_call('predict')
    with np.load(NN + '/preds.npz') as z:
        val = np.concatenate([dice_np(z[f'{d}__val'] > 0, SPL[d]['Y'][SPL[d]['val']] > 0) for d in SOURCES])
    shutil.copyfile(NN + '/preds.npz', NN_OUT + '/preds.npz')
    shutil.copyfile(f'{NN}/preprocessed/{NN_NAME}/nnUNetResEncUNetMPlans.json', NN_OUT + '/plans.json')
    json.dump(dict(tag='nnunet_all_s0', arch='nnunet', version=NN_VERSION, train_sets=SOURCES, epochs=NN_EPOCHS,
                   trainable_params=json.load(open(NN + '/info.json'))['params'], best_val_dice=float(val.mean())),
              open(NN_OUT + '/done.json', 'w'))
    if os.path.exists(NN_OUT + '/checkpoint_latest.safetensors'):  # my own file; the final weights are saved
        os.remove(NN_OUT + '/checkpoint_latest.safetensors')
    print(f'Dice on the source validation images: {val.mean():.4f}')
print('\nNNU-NET FINISHED')
