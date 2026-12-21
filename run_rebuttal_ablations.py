import os
import json
import copy
import argparse
from typing import Dict, Any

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


def run_single_config(
    name: str,
    base_state: Dict[str, Any],
    train_loader: DataLoader,
    eval_loader: DataLoader,
    init_pseudo: torch.Tensor,
    init_protos: torch.Tensor,
    device: torch.device,
    args: argparse.Namespace,
    cfg: Dict[str, Any],
) -> Dict[str, Any]:
    set_seed(args.seed)
    backbone, encoders, evid_heads = build_shared_models(
        views=args.views, embed_dim=args.embed_dim, num_classes=args.num_classes, device=device
    )
    backbone.load_state_dict(copy.deepcopy(base_state["backbone"]))
    for enc, sd in zip(encoders, base_state["projectors"]):
        enc.projector.load_state_dict(copy.deepcopy(sd))

    # Warmup evidence heads on initial pseudo-labels (5 epochs, frozen backbone)
    if cfg.get("do_warmup", True):
        stage_evidence_warmup(
            encoders=encoders,
            evid_heads=evid_heads,
            dataloader=train_loader,
            kmeans_pseudo=init_pseudo,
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
        lambda1=cfg.get("lambda1", args.lambda1),
        lambda2=cfg.get("lambda2", args.lambda2),
        lambda3=cfg.get("lambda3", args.lambda3),
        lambda4=cfg.get("lambda4", args.lambda4),
        lr=args.lr_b,
        prototypes=init_protos,
        tau_h=args.tau_h,
        kmeans_pseudo=init_pseudo,
        eval_loader=eval_loader,
        refresh_interval=cfg.get("refresh_interval", args.refresh_interval),
        lambda_bal=cfg.get("lambda_bal", args.lambda_bal),
        lambda_ent=0.0,
        use_denoised_supcon=cfg.get("use_denoised_supcon", True),
        supcon_gamma=args.supcon_gamma,
        gate_quantile=cfg.get("gate_quantile", args.gate_quantile),
        optimizer_type="sgd",
        weight_decay=args.weight_decay,
        disable_uncertainty=cfg.get("disable_uncertainty", False),
        disable_w_ale=cfg.get("disable_w_ale", False),
        disable_w_epis=cfg.get("disable_w_epis", False),
        use_amp=args.amp,
    )

    disable_eval_unc = cfg.get("disable_uncertainty", False) or cfg.get("disable_w_epis", False)
    ev = evaluate_pseudo_and_uncertainty(
        encoders, evid_heads, eval_loader, device,
        min_w=args.min_w, disable_uncertainty=disable_eval_unc,
    )
    prot_m = evaluate_prototype_head(encoders, protos_trained, eval_loader, device)
    feats_end, labels_end = extract_features(encoders, eval_loader, device)
    km_pred = kmeans_pseudo_labels(
        F.normalize(torch.stack(feats_end, dim=0).mean(dim=0), dim=1), num_classes=args.num_classes
    )
    km_m = evaluate_metrics(km_pred, labels_end)

    res = {
        "evidence_head": {
            "ACC": ev["pseudo_acc"],
            "NMI": ev["nmi"],
            "ARI": ev["ari"],
            "active_clusters": ev["num_active_clusters"],
        },
        "prototype_head": prot_m,
        "feature_kmeans": km_m,
    }
    print(
        f"==> [{name}] Evid: ACC={ev['pseudo_acc']*100:.2f}% NMI={ev['nmi']*100:.2f}% ARI={ev['ari']*100:.2f}% | "
        f"Prot: ACC={prot_m['ACC']*100:.2f}% | KM: ACC={km_m['ACC']*100:.2f}%"
    )
    return res


def main():
    parser = argparse.ArgumentParser(description="Run Table 3 (CIFAR-10) & C5 Dual-Uncertainty Ablations with C1 fix")
    parser.add_argument("--load_stage_a", type=str, required=True, help="Path to Stage A checkpoint (.pt)")
    parser.add_argument("--output_dir", type=str, default="outputs/rebuttal_ablations")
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
    parser.add_argument("--supcon_gamma", type=float, default=0.5)
    parser.add_argument("--gate_quantile", type=float, default=0.25)
    parser.add_argument("--min_w", type=float, default=0.1)
    parser.add_argument("--denom_sample", type=int, default=128)
    parser.add_argument("--noise_rate", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--only", type=str, default="all", choices=["all", "table3", "c5"])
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
    base_state = {"backbone": ckpt["backbone"], "projectors": ckpt["projectors"]}

    # Extract Stage A features & clean K-Means pseudo-labels once
    backbone, encoders, _ = build_shared_models(args.views, args.embed_dim, args.num_classes, device)
    backbone.load_state_dict(copy.deepcopy(base_state["backbone"]))
    for enc, sd in zip(encoders, base_state["projectors"]):
        enc.projector.load_state_dict(copy.deepcopy(sd))

    feats_a, labels_true = extract_features(encoders, eval_loader, device)
    fused_a = F.normalize(torch.stack(feats_a, dim=0).mean(dim=0), dim=1)
    concat_a = F.normalize(torch.cat(feats_a, dim=1), dim=1)
    clean_pseudo = kmeans_pseudo_labels(fused_a, num_classes=args.num_classes)
    clean_protos = build_prototypes(concat_a, clean_pseudo, num_classes=args.num_classes)
    stage_a_m = evaluate_metrics(clean_pseudo, labels_true)
    print(f"[Stage A K-Means] ACC={stage_a_m['ACC']*100:.2f}% NMI={stage_a_m['NMI']*100:.2f}% ARI={stage_a_m['ARI']*100:.2f}%")

    noisy_pseudo, _ = inject_symmetric_noise(
        clean_pseudo, num_classes=args.num_classes, noise_rate=args.noise_rate, seed=args.seed
    )
    noisy_protos = build_prototypes(concat_a, noisy_pseudo, num_classes=args.num_classes)
    noisy_m = evaluate_metrics(noisy_pseudo, labels_true)
    print(f"[Noisy Init ({args.noise_rate*100:.0f}%)] ACC={noisy_m['ACC']*100:.2f}% NMI={noisy_m['NMI']*100:.2f}% ARI={noisy_m['ARI']*100:.2f}%")

    out_path = os.path.join(args.output_dir, "rebuttal_ablations_summary.json")
    summary = {"stage_a_kmeans": stage_a_m, "noisy_init": noisy_m, "table3": {}, "c5_noisy30": {}}
    if os.path.exists(out_path):
        with open(out_path, "r", encoding="utf-8") as f:
            summary.update(json.load(f))

    if args.only in ("all", "table3"):
        # Table 3: CIFAR-10 loss-component ablation (consistent protocol, all with warmup + L_bal)
        table3_configs = [
            ("row1_ref_only", {"lambda1": 0.0, "lambda2": 0.0, "lambda3": 0.0, "lambda4": 0.0}),
            ("row2_ref_feat", {"lambda1": 0.0, "lambda2": args.lambda2, "lambda3": 0.0, "lambda4": 0.0}),
            ("row3_ref_clus", {"lambda1": 0.0, "lambda2": 0.0, "lambda3": args.lambda3, "lambda4": 0.0}),
            ("row4_ref_dist", {"lambda1": args.lambda1, "lambda2": 0.0, "lambda3": 0.0, "lambda4": 0.0}),
            ("row5_ref_feat_clus_evid", {"lambda1": 0.0, "lambda2": args.lambda2, "lambda3": args.lambda3, "lambda4": args.lambda4}),
            ("row6_ref_feat_dist_evid", {"lambda1": args.lambda1, "lambda2": args.lambda2, "lambda3": 0.0, "lambda4": args.lambda4}),
            ("row7_ref_clus_dist_evid", {"lambda1": args.lambda1, "lambda2": 0.0, "lambda3": args.lambda3, "lambda4": args.lambda4}),
            ("row8_full_wo_evid", {"lambda1": args.lambda1, "lambda2": args.lambda2, "lambda3": args.lambda3, "lambda4": 0.0}),
        ]
        for name, cfg in table3_configs:
            if name in summary["table3"]:
                print(f"=== [Table 3] Skipping completed {name} ===")
                continue
            print(f"\n=== [Table 3] Running {name} ===")
            summary["table3"][name] = run_single_config(
                name, base_state, train_loader, eval_loader, clean_pseudo, clean_protos, device, args, cfg
            )
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(summary, f, indent=2)

    if args.only in ("all", "c5"):
        # C5: Fine-grained dual-uncertainty & component ablation under 30% noise (refresh_interval=0, gate_quantile=0.4)
        # (full_dune and wo_both_unc already completed in v7)
        c5_base = {"refresh_interval": 0, "gate_quantile": 0.4}
        c5_configs = [
            ("wo_w_ale", {**c5_base, "disable_w_ale": True}),
            ("wo_w_epis", {**c5_base, "disable_w_epis": True}),
            ("wo_quantile_gate", {**c5_base, "gate_quantile": 0.0}),
            ("wo_dsupcon_infonce", {**c5_base, "use_denoised_supcon": False}),
        ]
        for name, cfg in c5_configs:
            if name in summary["c5_noisy30"]:
                print(f"=== [C5 @ 30% Noise] Skipping completed {name} ===")
                continue
            print(f"\n=== [C5 @ 30% Noise] Running {name} ===")
            summary["c5_noisy30"][name] = run_single_config(
                name, base_state, train_loader, eval_loader, noisy_pseudo, noisy_protos, device, args, cfg
            )
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(summary, f, indent=2)

    print(f"\nAll requested ablations saved to {out_path}")


if __name__ == "__main__":
    main()
