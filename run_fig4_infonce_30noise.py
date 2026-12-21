import os
import csv
import copy
import argparse

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from emd_up.datasets import MultiViewCIFAR10
from emd_up.utils import (
    set_seed,
    kmeans_pseudo_labels,
    build_prototypes,
    evaluate_metrics,
    inject_symmetric_noise,
    plot_pseudo_label_evolution,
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


def main():
    parser = argparse.ArgumentParser(description="Generate updated Fig 4 (DUNE InfoNCE @ 30% noise) reusing v7 w/o Unc CSV")
    parser.add_argument("--load_stage_a", type=str, required=True)
    parser.add_argument("--v7_csv", type=str, default="outputs/denoising_analysis_v7/pseudo_label_evolution.csv")
    parser.add_argument("--output_dir", type=str, default="outputs/fig4_infonce_30noise")
    parser.add_argument("--views", type=int, default=2)
    parser.add_argument("--embed_dim", type=int, default=128)
    parser.add_argument("--num_classes", type=int, default=10)
    parser.add_argument("--warmup_epochs", type=int, default=5)
    parser.add_argument("--stage_b_epochs", type=int, default=50)
    parser.add_argument("--lr_b", type=float, default=0.005)
    parser.add_argument("--lr_warmup", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=5e-4)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--noise_rate", type=float, default=0.3)
    parser.add_argument("--gate_quantile", type=float, default=0.4)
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
    backbone, encoders, evid_heads = build_shared_models(args.views, args.embed_dim, args.num_classes, device)
    backbone.load_state_dict(copy.deepcopy(ckpt["backbone"]))
    for enc, st in zip(encoders, ckpt["projectors"]):
        enc.projector.load_state_dict(copy.deepcopy(st))

    feats_a, labels_true = extract_features(encoders, eval_loader, device)
    fused_a = F.normalize(torch.stack(feats_a, dim=0).mean(dim=0), dim=1)
    concat_a = F.normalize(torch.cat(feats_a, dim=1), dim=1)
    clean_pseudo = kmeans_pseudo_labels(fused_a, num_classes=args.num_classes)
    stage_a_m = evaluate_metrics(clean_pseudo, labels_true)
    print(f"[Stage A K-Means] ACC={stage_a_m['ACC']*100:.2f}% NMI={stage_a_m['NMI']*100:.2f}% ARI={stage_a_m['ARI']*100:.2f}%")

    noisy_pseudo, _ = inject_symmetric_noise(
        clean_pseudo, num_classes=args.num_classes, noise_rate=args.noise_rate, seed=args.seed
    )
    noisy_protos = build_prototypes(concat_a, noisy_pseudo, num_classes=args.num_classes)
    noisy_m = evaluate_metrics(noisy_pseudo, labels_true)
    print(f"[Noisy Init (30%)] ACC={noisy_m['ACC']*100:.2f}% NMI={noisy_m['NMI']*100:.2f}% ARI={noisy_m['ARI']*100:.2f}%")

    stage_evidence_warmup(
        encoders=encoders,
        evid_heads=evid_heads,
        dataloader=train_loader,
        kmeans_pseudo=noisy_pseudo,
        device=device,
        epochs=args.warmup_epochs,
        num_classes=args.num_classes,
        lr=args.lr_warmup,
    )

    hist_dune = []
    ev0 = evaluate_pseudo_and_uncertainty(encoders, evid_heads, eval_loader, device, min_w=0.1)
    hist_dune.append({"epoch": 0, "pseudo_acc": ev0["pseudo_acc"], "pseudo_err": ev0["pseudo_err"], "nmi": ev0["nmi"], "ari": ev0["ari"]})
    print(f"  -> [Eval Train @ Epoch 0] Pseudo-ACC={ev0['pseudo_acc']*100:.2f}% Err={ev0['pseudo_err']*100:.2f}%")

    def _on_epoch(ep, encs, ehs):
        ev = evaluate_pseudo_and_uncertainty(encs, ehs, eval_loader, device, min_w=0.1)
        hist_dune.append({"epoch": ep, "pseudo_acc": ev["pseudo_acc"], "pseudo_err": ev["pseudo_err"], "nmi": ev["nmi"], "ari": ev["ari"]})
        print(f"  -> [Eval Train @ Epoch {ep}] Pseudo-ACC={ev['pseudo_acc']*100:.2f}% Err={ev['pseudo_err']*100:.2f}% NMI={ev['nmi']*100:.2f}% ARI={ev['ari']*100:.2f}%")

    stage_evidence_and_refinement(
        encoders=encoders,
        evid_heads=evid_heads,
        dataloader=train_loader,
        device=device,
        epochs=args.stage_b_epochs,
        num_classes=args.num_classes,
        lambda_hybrid=0.5,
        tau_p=0.5,
        denom_sample=128,
        lam_dirichlet=0.0,
        lam_conc=0.0,
        min_w=0.1,
        lambda1=0.5,
        lambda2=1.0,
        lambda3=0.5,
        lambda4=0.5,
        lr=args.lr_b,
        prototypes=noisy_protos,
        tau_h=0.2,
        kmeans_pseudo=noisy_pseudo,
        eval_loader=eval_loader,
        refresh_interval=0,
        lambda_bal=1.5,
        lambda_ent=0.0,
        use_denoised_supcon=False,
        gate_quantile=args.gate_quantile,
        optimizer_type="sgd",
        weight_decay=args.weight_decay,
        disable_uncertainty=False,
        use_amp=args.amp,
        on_epoch_end=_on_epoch,
    )

    # Load existing v7 w/o Uncertainty Denoising baseline curve
    hist_no_unc = []
    with open(args.v7_csv, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            hist_no_unc.append({
                "epoch": int(row["epoch"]),
                "pseudo_acc": float(row["no_unc_acc"]),
                "pseudo_err": float(row["no_unc_err"]),
                "nmi": float(row["no_unc_nmi"]),
                "ari": float(row["no_unc_ari"]),
            })

    out_csv = os.path.join(args.output_dir, "pseudo_label_evolution.csv")
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["epoch", "no_unc_acc", "no_unc_err", "no_unc_nmi", "no_unc_ari", "dune_acc", "dune_err", "dune_nmi", "dune_ari"])
        for r0, r1 in zip(hist_no_unc, hist_dune):
            w.writerow([
                r1["epoch"], r0["pseudo_acc"], r0["pseudo_err"], r0["nmi"], r0["ari"],
                r1["pseudo_acc"], r1["pseudo_err"], r1["nmi"], r1["ari"],
            ])

    plot_pseudo_label_evolution(
        hist_no_unc=hist_no_unc,
        hist_with_unc=hist_dune,
        save_path=os.path.join(args.output_dir, "pseudo_label_evolution.png"),
        stage_a_acc=stage_a_m["ACC"],
    )
    print(f"DONE_FIG4: final DUNE ACC={hist_dune[-1]['pseudo_acc']*100:.2f}% Err={hist_dune[-1]['pseudo_err']*100:.2f}%")


if __name__ == "__main__":
    main()
