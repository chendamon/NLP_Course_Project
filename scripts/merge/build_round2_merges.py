"""Compute 5-parent LoRA geometry and build 6 targeted rank-32 QR+SVD merged adapters (m5..m10)."""
import os
import json
import math
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

ROOT = Path(os.environ.get('PROJECT_ROOT', '.'))
SFT = ROOT / 'experiments/qwen3-lora-sft'
OUT = SFT / 'round2_merge'
ADAPTERS_OUT = OUT / 'merged_adapters'

PARENTS = {
    'v3':   SFT / 'qwen3-1.7b-sft-v3-lora-r16-1ep-A-20261211T021520Z/checkpoints/checkpoint-300',
    'v5':   SFT / 'qwen3-1.7b-sft-v5-5400-lora-r16-1ep-A-20261212T005746Z/checkpoints/checkpoint-1339',
    'tm01': SFT / 'toolmind-sft-01/step07/checkpoints/checkpoint-469',
    'tm02': SFT / 'toolmind-sft-02/step07/checkpoints/checkpoint-1628',
    'v9r1': SFT / 'sft_v9_r1/train_run/checkpoints/checkpoint-500',
}

RECIPES = {
    'm5_v3_70_v5_15_tm02_35':                dict(v3=0.70, v5=0.15, tm02=0.35),
    'm6_v3_65_v5_20_tm02_45':                dict(v3=0.65, v5=0.20, tm02=0.45),
    'm7_v3_55_v5_20_tm02_35_v9_20':          dict(v3=0.55, v5=0.20, tm02=0.35, v9r1=0.20),
    'm8_v3_65_v5_15_tm02_35_v9_20':          dict(v3=0.65, v5=0.15, tm02=0.35, v9r1=0.20),
    'm9_v3_55_v5_25_tm01_20_tm02_25':        dict(v3=0.55, v5=0.25, tm01=0.20, tm02=0.25),
    'm10_v3_65_v5_20_tm01_20_tm02_25_v9_15': dict(v3=0.65, v5=0.20, tm01=0.20, tm02=0.25, v9r1=0.15),
}

TARGET_RANK = 32
TARGET_ALPHA = 64  # keeps alpha/r = 2.0 identical to parents (r=16, alpha=32)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ADAPTERS_OUT.mkdir(parents=True, exist_ok=True)

    states = {}
    cfgs = {}
    scales = {}
    for name, path in PARENTS.items():
        cfg = json.loads((path / 'adapter_config.json').read_text())
        cfgs[name] = cfg
        scales[name] = cfg['lora_alpha'] / cfg['r']
        states[name] = load_file(str(path / 'adapter_model.safetensors'))
        assert len(states[name]) == 392, (name, len(states[name]))

    a_keys = sorted(k for k in states['v3'] if '.lora_A.' in k)
    names = list(PARENTS.keys())

    # 1. Compute exact Frobenius norms and pairwise cosine similarities in Delta-W space
    # <B1 A1, B2 A2>_F = tr((B1^T B2) (A2 A1^T))
    dots = {(n1, n2): 0.0 for n1 in names for n2 in names}
    for ak in a_keys:
        bk = ak.replace('.lora_A.', '.lora_B.')
        As = {n: states[n][ak].float() for n in names}
        Bs = {n: states[n][bk].float() for n in names}
        for i, n1 in enumerate(names):
            for j in range(i, len(names)):
                n2 = names[j]
                val = scales[n1] * scales[n2] * float(((Bs[n1].T @ Bs[n2]) * (As[n1] @ As[n2].T)).sum().item())
                dots[(n1, n2)] += val
                dots[(n2, n1)] += (val if i != j else 0.0)

    norms = {n: math.sqrt(max(0.0, dots[(n, n)])) for n in names}
    cosines = {
        n1: {n2: round(dots[(n1, n2)] / (norms[n1] * norms[n2] + 1e-12), 4) for n2 in names}
        for n1 in names
    }
    print('=== 5-PARENT LORA GEOMETRY ===')
    for n in names:
        print(f'  {n:6s} ||Delta W||_F = {norms[n]:.4f} | cos: {cosines[n]}')

    # 2. Build each rank-32 merged adapter via exact QR + thin SVD
    # Target representation: scale_out * B_out @ A_out = sum_i w_i * scale_i * B_i @ A_i
    # With scale_out = TARGET_ALPHA / TARGET_RANK = 2.0 == scale_i, we simply form:
    #   B_cat = [w_i * B_i],  A_cat = [A_i]  (so B_cat @ A_cat = sum_i w_i * B_i @ A_i)
    #   Q_B, R_B = qr(B_cat);  Q_A, R_A = qr(A_cat^T)
    #   U, S, Vh = svd(R_B @ R_A^T)
    #   keep top-r: B_out = Q_B @ U[:, :r] @ diag(sqrt(S[:r])), A_out = diag(sqrt(S[:r])) @ Vh[:r, :] @ Q_A^T
    scale_out = TARGET_ALPHA / TARGET_RANK
    summary = {'parents': {n: round(norms[n], 4) for n in names}, 'cosines': cosines, 'merges': {}}

    print('\n=== BUILDING 6 RANK-32 MERGED ADAPTERS ===')
    for mname, weights in RECIPES.items():
        merged = {}
        tot_energy = 0.0
        kept_energy = 0.0
        for ak in a_keys:
            bk = ak.replace('.lora_A.', '.lora_B.')
            b_list = []
            a_list = []
            for pname, w in weights.items():
                eff_w = w * (scales[pname] / scale_out)
                b_list.append(states[pname][bk].float() * eff_w)
                a_list.append(states[pname][ak].float())
            B_cat = torch.cat(b_list, dim=1)  # [d_out, sum_r]
            A_cat = torch.cat(a_list, dim=0)  # [sum_r, d_in]
            Qb, Rb = torch.linalg.qr(B_cat, mode='reduced')
            Qa, Ra = torch.linalg.qr(A_cat.T, mode='reduced')
            M = Rb @ Ra.T
            U, S, Vh = torch.linalg.svd(M, full_matrices=False)
            r = min(TARGET_RANK, S.numel())
            tot_energy += float((S ** 2).sum().item())
            kept_energy += float((S[:r] ** 2).sum().item())
            sq = torch.sqrt(S[:r].clamp_min(0.0))
            B_new = (Qb @ U[:, :r]) * sq[None, :]
            A_new = sq[:, None] * (Vh[:r, :] @ Qa.T)
            if r < TARGET_RANK:
                pad = TARGET_RANK - r
                B_new = torch.cat([B_new, torch.zeros(B_new.size(0), pad)], dim=1)
                A_new = torch.cat([A_new, torch.zeros(pad, A_new.size(1))], dim=0)
            merged[bk] = B_new.to(torch.float32).contiguous()
            merged[ak] = A_new.to(torch.float32).contiguous()

        frob = scale_out * math.sqrt(kept_energy)
        energy_pct = 100.0 * kept_energy / max(tot_energy, 1e-12)

        dest = ADAPTERS_OUT / mname
        if dest.exists():
            shutil.rmtree(dest)
        dest.mkdir(parents=True)
        save_file(merged, str(dest / 'adapter_model.safetensors'))

        out_cfg = dict(cfgs['v3'])
        out_cfg['r'] = TARGET_RANK
        out_cfg['lora_alpha'] = TARGET_ALPHA
        (dest / 'adapter_config.json').write_text(json.dumps(out_cfg, indent=2) + '\n')

        summary['merges'][mname] = dict(
            weights=weights,
            rank=TARGET_RANK,
            alpha=TARGET_ALPHA,
            frob_norm=round(frob, 4),
            energy_retained_pct=round(energy_pct, 4),
            path=str(dest),
        )
        print(f'  {mname:40s} | ||Delta W||_F = {frob:.4f} | SVD energy = {energy_pct:.3f}% | {weights}')

    (OUT / 'merge_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print('\nSaved merge_summary.json successfully.')


if __name__ == '__main__':
    main()
