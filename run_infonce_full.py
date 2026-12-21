import os
import json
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
    evaluate_uncertainty_error_correlation,
    plot_uncertainty_bin_errors,
    plot_uncertainty_roc_pr,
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
    evaluate_prototype_head,
)


def main():
    parser = argparse.ArgumentParser(description="Run Full DUNE (standard InfoNCE in Stage B) on CIFAR-10 natural noise")
    parser.add_argument("--load_stage_a", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="outputs/infonce_full")
    parser.add_argument("--views", type=int, default=2)
    parser.add_argument("--embed_dim", type=int, default=128)
    parser.add_argument("--num_classes", type=int, default=10)
    parser.add_argument("--warmup_epochs", type=int, default=5)
    parser.add_argument("--stage_b_epochs", type=int, default=50)
    parser.add_argument("--refresh_interval", type=int, default=5)
    parser.add_argument("--lr_b", type=float, default=0.005)
    parser.add_argument("--lr_warmup", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=5e-4)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--tau_h", type=float, default=0.2)
    parser.add_argument("--tau_p", type=float, default=0.5)
    parser.add_argument("--lambda_hybrid", type=float, default=0.5)
    parser.add_argument("--lambda1", type=float, default=0.5)
    parser.add_argument("--lambda2", type=float, default=1.0)
    parser.add_argument("--lambda3", type=float, default=0.5)
    parser.add_argument("--lambda4", type=float, default=0.5)
    parser.add_argument("--lambda_bal", type=float, default=1.5)
    parser.add_argument("--gate_quantile", type=float, default=0.25)
    parser.add_argument("--min_w", type=float, default=0.1)
    parser.add_argument("--denom_sample", type=int, default=128)
    parser.add_argument("--num_bins", type=int, default=5)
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
    clean_protos = build_prototypes(concat_a, clean_pseudo, num_classes=args.num_classes)
    stage_a_m = evaluate_metrics(clean_pseudo, labels_true)
    print(f"[Stage A K-Means] ACC={stage_a_m['ACC']*100:.2f}% NMI={stage_a_m['NMI']*100:.2f}% ARI={stage_a_m['ARI']*100:.2f}%")

    stage_evidence_warmup(
        encoders=encoders,
        evid_heads=evid_heads,
        dataloader=train_loader,
        kmeans_pseudo=clean_pseudo,
        device=device,
        epochs=args.warmup_epochs,
        num_classes=args.num_classes,
        lr=args.lr_warmup,
    )

    _, protos_trained = stage_evidence_and_refinement(
        encoders=encoders,
        evid_heads=evid_heads,
        dataloader=train_loader,
        device=device,
        epochs=args.stage_b_epochs,
        num_classes=args.num_classes,
        lambda_hybrid=args.lambda_hybrid,
        tau_p=args.tau_p,
        denom_sample=args.denom_sample,
        lam_dirichlet=0.0,
        lam_conc=0.0,
        min_w=args.min_w,
        lambda1=args.lambda1,
        lambda2=args.lambda2,
        lambda3=args.lambda3,
        lambda4=args.lambda4,
        lr=args.lr_b,
        prototypes=clean_protos,
        tau_h=args.tau_h,
        kmeans_pseudo=clean_pseudo,
        eval_loader=eval_loader,
        refresh_interval=args.refresh_interval,
        lambda_bal=args.lambda_bal,
        lambda_ent=0.0,
        use_denoised_supcon=False,
        gate_quantile=args.gate_quantile,
        optimizer_type="sgd",
        weight_decay=args.weight_decay,
        disable_uncertainty=False,
        use_amp=args.amp,
    )

    # Save trained Stage B weights immediately before evaluation/plotting
    torch.save({
        "backbone": backbone.state_dict(),
        "projectors": [enc.projector.state_dict() for enc in encoders],
        "evid_heads": [eh.state_dict() for eh in evid_heads],
        "prototypes": protos_trained,
    }, os.path.join(args.output_dir, "stage_b_infonce_ckpt.pt"))

    ev = evaluate_pseudo_and_uncertainty(encoders, evid_heads, eval_loader, device, min_w=args.min_w)
    prot_m = evaluate_prototype_head(encoders, protos_trained, eval_loader, device)
    feats_end, labels_end = extract_features(encoders, eval_loader, device)
    km_pred = kmeans_pseudo_labels(
        F.normalize(torch.stack(feats_end, dim=0).mean(dim=0), dim=1), num_classes=args.num_classes
    )
    km_m = evaluate_metrics(km_pred, labels_end)

    errors = ev["errors"]
    unc_dict = ev["uncertainties"]
    unc_corr = {
        key: evaluate_uncertainty_error_correlation(errors, unc_dict[key], num_bins=args.num_bins)
        for key in ("u_ale", "u_epi", "u_mi", "u_total")
    }

    summary = {
        "stage_a_kmeans": stage_a_m,
        "evidence_head": {
            "ACC": ev["pseudo_acc"],
            "ERR": ev["pseudo_err"],
            "NMI": ev["nmi"],
            "ARI": ev["ari"],
            "active_clusters": ev["num_active_clusters"],
        },
        "prototype_head": prot_m,
        "feature_kmeans": km_m,
        "weight_comparison": ev["weight_stats"],
        "uncertainty_error_correlation": unc_corr,
    }
    out_path = os.path.join(args.output_dir, "infonce_full_summary.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    plot_uncertainty_bin_errors(
        unc_corr,
        save_path=os.path.join(args.output_dir, "uncertainty_bin_error.png"),
    )
    plot_uncertainty_roc_pr(
        errors,
        unc_dict,
        save_path=os.path.join(args.output_dir, "uncertainty_roc_pr.png"),
    )

    print(
        f"=== [Full DUNE (InfoNCE)] Evid: ACC={ev['pseudo_acc']*100:.2f}% NMI={ev['nmi']*100:.2f}% ARI={ev['ari']*100:.2f}% | "
        f"Prot: ACC={prot_m['ACC']*100:.2f}% | KM: ACC={km_m['ACC']*100:.2f}% ==="
    )
    for k in ("u_ale", "u_epi", "u_mi", "u_total"):
        print(f"  [{k}] AUROC={unc_corr[k]['auroc']:.4f} AUPRC={unc_corr[k]['auprc']:.4f}")
    print(f"Saved summary and plots to {args.output_dir}")


if __name__ == "__main__":
    main()
