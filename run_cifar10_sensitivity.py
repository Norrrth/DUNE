import os
import json
import copy
import argparse

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm

from emd_up.datasets import MultiViewCIFAR10
from emd_up.utils import (
    set_seed,
    kmeans_pseudo_labels,
    build_prototypes,
    evaluate_metrics,
)
from run_experiment import (
    IndexedDataset,
    extract_features,
    stage_evidence_warmup,
    stage_evidence_and_refinement,
)
from run_denoising_analysis import (
    build_shared_models,
    evaluate_pseudo_and_uncertainty,
)


def plot_3d_sensitivity(tau_h_vals, tau_p_vals, acc_grid, save_path):
    """Plot 3D bar sensitivity matching the exact visual style of the other 5 datasets."""
    fig = plt.figure(figsize=(6.5, 5.6))
    ax = fig.add_subplot(111, projection="3d")

    nh, np_ = len(tau_h_vals), len(tau_p_vals)
    xpos, ypos = np.meshgrid(np.arange(nh), np.arange(np_), indexing="ij")
    xpos = xpos.ravel()
    ypos = ypos.ravel()
    zpos = np.zeros_like(xpos, dtype=float)
    dz = acc_grid.ravel()
    dx = dy = 0.62

    zmin, zmax = float(dz.min()), float(dz.max())
    norm = plt.Normalize(vmin=zmin, vmax=zmax)
    colors = cm.viridis(norm(dz))

    ax.bar3d(xpos - dx / 2, ypos - dy / 2, zpos, dx, dy, dz, color=colors, shade=True, edgecolor="none")

    ax.set_xticks(np.arange(nh))
    ax.set_xticklabels([f"{v:.1f}" for v in tau_h_vals], fontsize=10)
    ax.set_yticks(np.arange(np_))
    ax.set_yticklabels([f"{v:.1f}" for v in tau_p_vals], fontsize=10)
    ax.set_xlabel(r"$\tau_H$", fontsize=11, labelpad=8)
    ax.set_ylabel(r"$\tau_P$", fontsize=11, labelpad=8)
    ax.set_zlabel("ACC (%)", fontsize=11, labelpad=6)

    top_lim = max(85.0, np.ceil((zmax + 3.0) / 10.0) * 10.0)
    ax.set_zlim(0, top_lim)
    ax.view_init(elev=30, azim=-45)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="5x5 (tau_h, tau_p) sensitivity sweep on CIFAR-10")
    parser.add_argument("--load_stage_a", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="outputs/cifar10_sensitivity")
    parser.add_argument("--views", type=int, default=2)
    parser.add_argument("--embed_dim", type=int, default=128)
    parser.add_argument("--num_classes", type=int, default=10)
    parser.add_argument("--warmup_epochs", type=int, default=5)
    parser.add_argument("--stage_b_epochs", type=int, default=10)
    parser.add_argument("--lr_b", type=float, default=0.005)
    parser.add_argument("--lr_warmup", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=5e-4)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--amp", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(args.seed)

    full_train = MultiViewCIFAR10(views=args.views, train=True)
    full_test = MultiViewCIFAR10(views=args.views, train=False)
    full_dataset = torch.utils.data.ConcatDataset([full_train, full_test])
    train_base, _ = torch.utils.data.random_split(full_dataset, [50000, 10000])
    train_ds = IndexedDataset(train_base)

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=True, drop_last=True,
    )
    eval_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True, drop_last=False,
    )

    ckpt = torch.load(args.load_stage_a, map_location=device)
    backbone0, encoders0, evid0 = build_shared_models(args.views, args.embed_dim, args.num_classes, device)
    backbone0.load_state_dict(copy.deepcopy(ckpt["backbone"]))
    for enc, st in zip(encoders0, ckpt["projectors"]):
        enc.projector.load_state_dict(copy.deepcopy(st))

    feats_a, labels_true = extract_features(encoders0, eval_loader, device)
    fused_a = F.normalize(torch.stack(feats_a, dim=0).mean(dim=0), dim=1)
    concat_a = F.normalize(torch.cat(feats_a, dim=1), dim=1)
    clean_pseudo = kmeans_pseudo_labels(fused_a, num_classes=args.num_classes)
    clean_protos = build_prototypes(concat_a, clean_pseudo, num_classes=args.num_classes)

    # Shared 5-epoch warmup once so all 25 grid points start from the exact same calibrated state
    stage_evidence_warmup(
        encoders=encoders0,
        evid_heads=evid0,
        dataloader=train_loader,
        kmeans_pseudo=clean_pseudo,
        device=device,
        epochs=args.warmup_epochs,
        num_classes=args.num_classes,
        lr=args.lr_warmup,
    )
    warm_state = {
        "backbone": copy.deepcopy(backbone0.state_dict()),
        "projectors": [copy.deepcopy(enc.projector.state_dict()) for enc in encoders0],
        "evid_heads": [copy.deepcopy(eh.state_dict()) for eh in evid0],
    }

    tau_h_vals = [0.1, 0.2, 0.3, 0.4, 0.5]
    tau_p_vals = [0.1, 0.2, 0.3, 0.4, 0.5]
    json_path = os.path.join(args.output_dir, "sensitivity_grid.json")
    results = {}
    if os.path.exists(json_path):
        with open(json_path, "r", encoding="utf-8") as f:
            results = json.load(f)

    for th in tau_h_vals:
        for tp in tau_p_vals:
            key = f"{th:.1f}_{tp:.1f}"
            if key in results:
                print(f"[Skip] tau_h={th:.1f}, tau_p={tp:.1f} -> ACC={results[key]['ACC']*100:.2f}%")
                continue
            print(f"\n=== Grid point tau_h={th:.1f}, tau_p={tp:.1f} ===")
            set_seed(args.seed)
            bb, encs, ehs = build_shared_models(args.views, args.embed_dim, args.num_classes, device)
            bb.load_state_dict(copy.deepcopy(warm_state["backbone"]))
            for enc, st in zip(encs, warm_state["projectors"]):
                enc.projector.load_state_dict(copy.deepcopy(st))
            for eh, st in zip(ehs, warm_state["evid_heads"]):
                eh.load_state_dict(copy.deepcopy(st))

            stage_evidence_and_refinement(
                encoders=encs,
                evid_heads=ehs,
                dataloader=train_loader,
                device=device,
                epochs=args.stage_b_epochs,
                num_classes=args.num_classes,
                lambda_hybrid=0.5,
                tau_p=tp,
                denom_sample=128,
                lam_dirichlet=0.0,
                lam_conc=0.0,
                min_w=0.1,
                lambda1=0.5,
                lambda2=1.0,
                lambda3=0.5,
                lambda4=0.5,
                lr=args.lr_b,
                prototypes=clean_protos,
                tau_h=th,
                kmeans_pseudo=clean_pseudo,
                eval_loader=eval_loader,
                refresh_interval=5,
                lambda_bal=1.5,
                lambda_ent=0.0,
                use_denoised_supcon=False,
                gate_quantile=0.25,
                optimizer_type="sgd",
                weight_decay=args.weight_decay,
                disable_uncertainty=False,
                use_amp=args.amp,
            )

            ev = evaluate_pseudo_and_uncertainty(encs, ehs, eval_loader, device, min_w=0.1)
            results[key] = {
                "tau_h": th,
                "tau_p": tp,
                "ACC": ev["pseudo_acc"],
                "NMI": ev["nmi"],
                "ARI": ev["ari"],
            }
            print(f"==> [tau_h={th:.1f}, tau_p={tp:.1f}] ACC={ev['pseudo_acc']*100:.2f}% NMI={ev['nmi']*100:.2f}% ARI={ev['ari']*100:.2f}%")
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(results, f, indent=2)

    acc_grid = np.zeros((len(tau_h_vals), len(tau_p_vals)), dtype=float)
    for i, th in enumerate(tau_h_vals):
        for j, tp in enumerate(tau_p_vals):
            acc_grid[i, j] = results[f"{th:.1f}_{tp:.1f}"]["ACC"] * 100.0

    fig_path = os.path.join(args.output_dir, "cifar10_sensitivity_python.png")
    plot_3d_sensitivity(tau_h_vals, tau_p_vals, acc_grid, fig_path)
    print(f"Saved sensitivity grid plot to {fig_path}")


if __name__ == "__main__":
    main()
