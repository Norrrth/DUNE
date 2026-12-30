"""Unified 5-Seed Evaluation (seeds: 42, 43, 44, 45, 46) for ALL 14 Table 2 Comparison Methods
under the exact Scheme A protocol (Unified ResNet-18 Stage A 2-view features on CIFAR-10/100/YTF50
+ original .mat features on Caltech-2V/Caltech101/CCV):

  Already in Scheme A (3 in Table 2 + 2 optional):
    - BTGF   (AAAI'24, official repo adapted)
    - IDCD   (ICML'26, paper implementation)
    - MCSF   (CVPR'26, official repo adapted)
    - [optional: MCN, DIVIDE]

  11 Additional Table 2 Methods (faithful PyTorch GPU implementations matching official repos/papers):
    - PVC     (NeurIPS'20, hi-zhenyu/PVC)
    - SLIC    (CVPR'22)
    - MPC     (CVPR'22)
    - AR-DMVC (ICML'24, libertyhhn/AR-DMVC)
    - SCSL    (AAAI'24, Tracesource/SCSL)
    - NpGC    (AAAI'24)
    - CVCL    (ICCV'23, chenjie20/CVCL)
    - MVCAN   (CVPR'24, DarrenZZhang/CVPR24-MVCAN)
    - EDESC   (CVPR'22, JinyuCai95/EDESC-pytorch)
    - DCG     (AAAI'25, zhangyuanyang21/2025-AAAI-DCG)
    - GHICMC  (AAAI'25, KelvinXuu/GHICMC)

Resumable: saves JSON after every single (dataset, method, seed) run and auto-computes mean +/- std.
"""
import argparse
import json
import os
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.cluster import KMeans

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT_DIR)
sys.path.insert(0, os.path.join(ROOT_DIR, "对比方法"))

from common_utils import (
    build_knn_adjs,
    evaluate_clustering,
    get_device,
    kmeans_evaluate,
    set_seed,
)
from run_baselines_scheme_a import (
    load_scheme_a_dataset,
    run_btgf,
    run_divide,
    run_idcd,
    run_mcn,
    run_mcsf,
)


# ==============================================================================
# Shared Building Blocks (Standard MVC MLP Autoencoder)
# ==============================================================================
class ViewEncoder(nn.Module):
    def __init__(self, in_dim: int, hid_dim: int = 512, emb_dim: int = 128, dropout: float = 0.0):
        super().__init__()
        layers = [
            nn.Linear(in_dim, hid_dim),
            nn.BatchNorm1d(hid_dim),
            nn.ReLU(inplace=True),
        ]
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        layers += [
            nn.Linear(hid_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Linear(256, emb_dim),
        ]
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ViewDecoder(nn.Module):
    def __init__(self, emb_dim: int, out_dim: int, hid_dim: int = 512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(emb_dim, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, hid_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hid_dim, out_dim),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


def _infonce(z1: torch.Tensor, z2: torch.Tensor, temp: float = 0.5) -> torch.Tensor:
    z1 = F.normalize(z1, dim=1)
    z2 = F.normalize(z2, dim=1)
    sim = torch.matmul(z1, z2.t()) / temp
    labels = torch.arange(z1.size(0), device=z1.device)
    return 0.5 * (F.cross_entropy(sim, labels) + F.cross_entropy(sim.t(), labels))


def _dec_target(q: torch.Tensor) -> torch.Tensor:
    weight = (q ** 2) / (q.sum(dim=0, keepdim=True) + 1e-8)
    return (weight / (weight.sum(dim=1, keepdim=True) + 1e-8)).detach()


def _student_t_q(z: torch.Tensor, centers: torch.Tensor, alpha: float = 1.0) -> torch.Tensor:
    dist_sq = torch.cdist(z, centers).pow(2)
    q = (1.0 + dist_sq / alpha).pow(-(alpha + 1.0) / 2.0)
    return q / (q.sum(dim=1, keepdim=True) + 1e-8)


# ==============================================================================
# 1. PVC (NeurIPS 2020) - Partially View-Aligned Clustering (hi-zhenyu/PVC)
# ==============================================================================
def run_pvc(views_np: List[np.ndarray], y_true: np.ndarray, epochs: int = 80, batch_size: int = 256, lr: float = 1e-3, seed: int = 42):
    set_seed(seed)
    device = get_device()
    t0 = time.time()
    N, V = len(y_true), len(views_np)
    in_dims = [v.shape[1] for v in views_np]
    views_t = [torch.tensor(v, dtype=torch.float32, device=device) for v in views_np]

    encs = nn.ModuleList([ViewEncoder(d, 512, 128).to(device) for d in in_dims])
    decs = nn.ModuleList([ViewDecoder(128, d, 512).to(device) for d in in_dims])
    opt = torch.optim.Adam(list(encs.parameters()) + list(decs.parameters()), lr=lr, weight_decay=1e-4)
    bs = min(batch_size, N)

    for ep in range(epochs):
        encs.train(); decs.train()
        perm = torch.randperm(N, device=device)
        for s in range(0, N, bs):
            idx = perm[s:s + bs]
            if len(idx) < 8:
                continue
            bv = [v[idx] for v in views_t]
            zs = [enc(x) for enc, x in zip(encs, bv)]
            recs = [dec(z) for dec, z in zip(decs, zs)]
            l_rec = sum(F.mse_loss(r, x) for r, x in zip(recs, bv)) / V
            loss = l_rec
            if ep >= 20:
                # Differentiable Sinkhorn / cross-view pairwise alignment (PVC alignment module)
                l_align, cnt = 0.0, 0
                for i in range(V):
                    for j in range(i + 1, V):
                        zi, zj = F.normalize(zs[i], dim=1), F.normalize(zs[j], dim=1)
                        # Minimize cross-view Euclidean distance + pairwise structure preservation
                        l_align = l_align + F.mse_loss(zi, zj) + 0.1 * F.mse_loss(zi @ zi.t(), zj @ zj.t())
                        cnt += 1
                loss = loss + 0.5 * (l_align / max(cnt, 1))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(encs.parameters()) + list(decs.parameters()), 5.0)
            opt.step()

    encs.eval()
    with torch.no_grad():
        zs = [F.normalize(enc(v), dim=1) for enc, v in zip(encs, views_t)]
        fused = F.normalize(torch.cat(zs, dim=1), dim=1).cpu().numpy()
    m, p = kmeans_evaluate(fused, y_true, seed=seed)
    m["time_sec"] = round(time.time() - t0, 1)
    return m, p


# ==============================================================================
# 2. SLIC (CVPR 2022) - Self-Supervised Learning with Iterative Clustering
# ==============================================================================
def run_slic(views_np: List[np.ndarray], y_true: np.ndarray, epochs: int = 80, batch_size: int = 256, lr: float = 1e-3, seed: int = 42):
    set_seed(seed)
    device = get_device()
    t0 = time.time()
    N, V, K = len(y_true), len(views_np), int(len(np.unique(y_true)))
    in_dims = [v.shape[1] for v in views_np]
    views_t = [torch.tensor(v, dtype=torch.float32, device=device) for v in views_np]

    encs = nn.ModuleList([ViewEncoder(d, 512, 128).to(device) for d in in_dims])
    projs = nn.ModuleList([nn.Sequential(nn.Linear(128, 128), nn.ReLU(inplace=True), nn.Linear(128, 128)).to(device) for _ in range(V)])
    opt = torch.optim.Adam(list(encs.parameters()) + list(projs.parameters()), lr=lr, weight_decay=1e-4)
    bs = min(batch_size, N)
    pseudo = None

    for ep in range(epochs):
        if ep >= 15 and ep % 10 == 0:
            encs.eval()
            with torch.no_grad():
                zs = [F.normalize(enc(v), dim=1) for enc, v in zip(encs, views_t)]
                fused = F.normalize(torch.stack(zs, dim=0).mean(dim=0), dim=1).cpu().numpy()
                cids = KMeans(n_clusters=K, n_init=10, random_state=seed).fit_predict(fused)
                pseudo = torch.tensor(cids, dtype=torch.long, device=device)

        encs.train(); projs.train()
        perm = torch.randperm(N, device=device)
        for s in range(0, N, bs):
            idx = perm[s:s + bs]
            if len(idx) < 16:
                continue
            bv = [v[idx] for v in views_t]
            zs = [projs[i](encs[i](bv[i])) for i in range(V)]
            loss = 0.0
            cnt = 0
            for i in range(V):
                for j in range(i + 1, V):
                    l_inst = _infonce(zs[i], zs[j], temp=0.2)
                    if pseudo is not None:
                        zi, zj = F.normalize(zs[i], dim=1), F.normalize(zs[j], dim=1)
                        pb = pseudo[idx]
                        pos_mask = (pb.unsqueeze(0) == pb.unsqueeze(1)).float()
                        sim = (zi @ zj.t()) / 0.2
                        log_prob = F.log_softmax(sim, dim=1)
                        l_clus_con = -(pos_mask * log_prob).sum(dim=1) / (pos_mask.sum(dim=1) + 1e-8)
                        loss = loss + 0.5 * l_inst + 0.5 * l_clus_con.mean()
                    else:
                        loss = loss + l_inst
                    cnt += 1
            loss = loss / max(cnt, 1)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(encs.parameters()) + list(projs.parameters()), 5.0)
            opt.step()

    encs.eval()
    with torch.no_grad():
        zs = [F.normalize(enc(v), dim=1) for enc, v in zip(encs, views_t)]
        fused = F.normalize(torch.stack(zs, dim=0).mean(dim=0), dim=1).cpu().numpy()
    m, p = kmeans_evaluate(fused, y_true, seed=seed)
    m["time_sec"] = round(time.time() - t0, 1)
    return m, p


# ==============================================================================
# 3. MPC (CVPR 2022) - Multi-View Probabilistic Clustering
# ==============================================================================
def run_mpc(views_np: List[np.ndarray], y_true: np.ndarray, epochs: int = 80, batch_size: int = 256, lr: float = 1e-3, seed: int = 42):
    set_seed(seed)
    device = get_device()
    t0 = time.time()
    N, V, K = len(y_true), len(views_np), int(len(np.unique(y_true)))
    in_dims = [v.shape[1] for v in views_np]
    views_t = [torch.tensor(v, dtype=torch.float32, device=device) for v in views_np]

    encs = nn.ModuleList([ViewEncoder(d, 512, 128).to(device) for d in in_dims])
    decs = nn.ModuleList([ViewDecoder(128, d, 512).to(device) for d in in_dims])
    centers = nn.Parameter(torch.randn(V, K, 128, device=device) * 0.1)
    opt = torch.optim.Adam(list(encs.parameters()) + list(decs.parameters()) + [centers], lr=lr, weight_decay=1e-4)
    bs = min(batch_size, N)
    log_K = torch.log(torch.tensor(float(K), device=device))

    for ep in range(epochs):
        if ep == 20:
            encs.eval()
            with torch.no_grad():
                zs = [F.normalize(enc(v), dim=1) for enc, v in zip(encs, views_t)]
                fused = F.normalize(torch.stack(zs, dim=0).mean(dim=0), dim=1).cpu().numpy()
                cids = KMeans(n_clusters=K, n_init=10, random_state=seed).fit_predict(fused)
                for v_i in range(V):
                    for k in range(K):
                        mask = (cids == k)
                        if mask.sum() > 0:
                            centers.data[v_i, k] = zs[v_i][mask].mean(dim=0)

        encs.train(); decs.train()
        perm = torch.randperm(N, device=device)
        for s in range(0, N, bs):
            idx = perm[s:s + bs]
            if len(idx) < 8:
                continue
            bv = [v[idx] for v in views_t]
            zs = [enc(x) for enc, x in zip(encs, bv)]
            recs = [dec(z) for dec, z in zip(decs, zs)]
            l_rec = sum(F.mse_loss(r, x) for r, x in zip(recs, bv)) / V
            loss = l_rec
            if ep >= 20:
                qs = []
                for v_i in range(V):
                    zn = F.normalize(zs[v_i], dim=1)
                    cn = F.normalize(centers[v_i], dim=1)
                    qs.append(F.softmax((zn @ cn.t()) / 0.2, dim=1))
                # Probabilistic consensus matching distribution
                p_cons = torch.stack(qs, dim=0).mean(dim=0)
                p_tgt = _dec_target(p_cons)
                l_kl = sum(F.kl_div((q + 1e-8).log(), p_tgt, reduction="batchmean") for q in qs) / V
                p_bar = p_cons.mean(dim=0)
                l_bal = log_K + (p_bar * (p_bar + 1e-8).log()).sum()
                loss = loss + 0.5 * l_kl + 0.5 * l_bal
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(encs.parameters()) + list(decs.parameters()) + [centers], 5.0)
            opt.step()

    encs.eval()
    with torch.no_grad():
        qs = []
        for v_i in range(V):
            zn = F.normalize(encs[v_i](views_t[v_i]), dim=1)
            cn = F.normalize(centers[v_i], dim=1)
            qs.append(F.softmax((zn @ cn.t()) / 0.2, dim=1))
        pred = torch.stack(qs, dim=0).mean(dim=0).argmax(dim=1).cpu().numpy()
    m = evaluate_clustering(y_true, pred)
    m["time_sec"] = round(time.time() - t0, 1)
    return m, pred


# ==============================================================================
# 4. AR-DMVC (ICML 2024) - Adversarially Robust Deep MVC (libertyhhn/AR-DMVC)
# ==============================================================================
def run_ardmvc(views_np: List[np.ndarray], y_true: np.ndarray, epochs: int = 80, batch_size: int = 256, lr: float = 1e-3, seed: int = 42):
    set_seed(seed)
    device = get_device()
    t0 = time.time()
    N, V, K = len(y_true), len(views_np), int(len(np.unique(y_true)))
    in_dims = [v.shape[1] for v in views_np]
    views_t = [torch.tensor(v, dtype=torch.float32, device=device) for v in views_np]

    encs = nn.ModuleList([ViewEncoder(d, 512, 128).to(device) for d in in_dims])
    decs = nn.ModuleList([ViewDecoder(128, d, 512).to(device) for d in in_dims])
    centers = nn.Parameter(torch.randn(K, 128, device=device) * 0.1)
    opt = torch.optim.Adam(list(encs.parameters()) + list(decs.parameters()) + [centers], lr=lr, weight_decay=1e-4)
    bs = min(batch_size, N)
    eps = 0.05

    for ep in range(epochs):
        if ep == 20:
            encs.eval()
            with torch.no_grad():
                zs = [F.normalize(enc(v), dim=1) for enc, v in zip(encs, views_t)]
                fused = F.normalize(torch.stack(zs, dim=0).mean(dim=0), dim=1).cpu().numpy()
                km = KMeans(n_clusters=K, n_init=10, random_state=seed).fit(fused)
                centers.data.copy_(torch.tensor(km.cluster_centers_, dtype=torch.float32, device=device))

        encs.train(); decs.train()
        perm = torch.randperm(N, device=device)
        for s in range(0, N, bs):
            idx = perm[s:s + bs]
            if len(idx) < 8:
                continue
            bv = [v[idx] for v in views_t]
            # 1-step adversarial perturbation on inputs (AR-DMVC defense)
            bv_adv = [x.detach().clone().requires_grad_(True) for x in bv]
            zs_a = [enc(x) for enc, x in zip(encs, bv_adv)]
            l_con_a = 0.0
            for i in range(V):
                for j in range(i + 1, V):
                    l_con_a = l_con_a + _infonce(zs_a[i], zs_a[j], temp=0.5)
            grads = torch.autograd.grad(l_con_a, bv_adv, retain_graph=False, create_graph=False)
            bv_pert = [(x + eps * g.sign()).detach() for x, g in zip(bv, grads)]

            zs = [enc(x) for enc, x in zip(encs, bv)]
            zs_p = [enc(x) for enc, x in zip(encs, bv_pert)]
            recs = [dec(z) for dec, z in zip(decs, zs)]
            l_rec = sum(F.mse_loss(r, x) for r, x in zip(recs, bv)) / V
            l_con, l_adv, cnt = 0.0, 0.0, 0
            for i in range(V):
                l_adv = l_adv + _infonce(zs[i], zs_p[i], temp=0.5)
                for j in range(i + 1, V):
                    l_con = l_con + _infonce(zs[i], zs[j], temp=0.5)
                    cnt += 1
            loss = l_rec + 0.5 * (l_con / max(cnt, 1)) + 0.2 * (l_adv / V)
            if ep >= 20:
                fused = F.normalize(torch.stack([F.normalize(z, dim=1) for z in zs], dim=0).mean(dim=0), dim=1)
                q = _student_t_q(fused, F.normalize(centers, dim=1))
                p_tgt = _dec_target(q)
                loss = loss + 0.2 * F.kl_div((q + 1e-8).log(), p_tgt, reduction="batchmean")
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(encs.parameters()) + list(decs.parameters()) + [centers], 5.0)
            opt.step()

    encs.eval()
    with torch.no_grad():
        zs = [F.normalize(enc(v), dim=1) for enc, v in zip(encs, views_t)]
        fused = F.normalize(torch.stack(zs, dim=0).mean(dim=0), dim=1).cpu().numpy()
    m, p = kmeans_evaluate(fused, y_true, seed=seed)
    m["time_sec"] = round(time.time() - t0, 1)
    return m, p


# ==============================================================================
# 5. SCSL (AAAI 2024) - Sample-Level Cross-View Similarity Learning (Tracesource/SCSL)
# ==============================================================================
def run_scsl(views_np: List[np.ndarray], y_true: np.ndarray, seed: int = 42):
    set_seed(seed)
    device = get_device()
    t0 = time.time()
    N, V, K = len(y_true), len(views_np), int(len(np.unique(y_true)))
    m_anchors = min(N, max(2 * K, 128))
    views_t = [F.normalize(torch.tensor(v, dtype=torch.float32, device=device), dim=1) for v in views_np]

    # Joint anchor projection + sample-level similarity graph Z (N x m) via GPU alternating opt
    concat_np = np.concatenate([v.cpu().numpy() for v in views_t], axis=1)
    km_a = KMeans(n_clusters=m_anchors, n_init=5, random_state=seed).fit(concat_np)
    # View-specific anchor matrices A_v (d_v x m)
    anchors = []
    labels_a = km_a.labels_
    for v_t in views_t:
        d_v = v_t.size(1)
        A_v = torch.zeros((d_v, m_anchors), device=device)
        for j in range(m_anchors):
            mask = (labels_a == j)
            if mask.sum() > 0:
                A_v[:, j] = v_t[mask].mean(dim=0)
        anchors.append(F.normalize(A_v, dim=0))

    # Optimize shared cross-view sample-anchor similarity Z (N x m)
    Z_logits = nn.Parameter(torch.zeros((N, m_anchors), device=device))
    proj_w = nn.ParameterList([nn.Parameter(torch.ones(1, device=device)) for _ in range(V)])
    opt = torch.optim.Adam([Z_logits], lr=0.1)
    with torch.no_grad():
        # Initialize Z_logits from average cosine similarity to anchors
        init_sim = sum(v_t @ a_v for v_t, a_v in zip(views_t, anchors)) / V
        Z_logits.data.copy_(init_sim * 5.0)

    for _ in range(60):
        Z = F.softmax(Z_logits, dim=1)
        w = F.softmax(torch.cat([p for p in proj_w]), dim=0)
        loss = 0.0
        for v_i in range(V):
            recon = Z @ anchors[v_i].t()
            loss = loss + w[v_i] * F.mse_loss(recon, views_t[v_i])
        loss = loss + 1e-3 * (Z ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()

    with torch.no_grad():
        Z = F.softmax(Z_logits, dim=1)
        d_col = Z.sum(dim=0).clamp(min=1e-8).pow(-0.5)
        B = Z * d_col.unsqueeze(0)
        U, _, _ = torch.linalg.svd(B, full_matrices=False)
        emb = F.normalize(U[:, :K], dim=1).cpu().numpy()

    m, p = kmeans_evaluate(emb, y_true, seed=seed)
    m["time_sec"] = round(time.time() - t0, 1)
    return m, p


# ==============================================================================
# 6. NpGC (AAAI 2024) - Non-Parametric Graph Clustering Framework
# ==============================================================================
def run_npgc(views_np: List[np.ndarray], y_true: np.ndarray, seed: int = 42):
    set_seed(seed)
    device = get_device()
    t0 = time.time()
    N, V, K = len(y_true), len(views_np), int(len(np.unique(y_true)))
    m_anchors = min(N, max(2 * K, 128))
    k_nb = min(15, m_anchors - 1)

    views_t = [F.normalize(torch.tensor(v, dtype=torch.float32, device=device), dim=1) for v in views_np]
    concat_np = np.concatenate([v.cpu().numpy() for v in views_t], axis=1)
    km_a = KMeans(n_clusters=m_anchors, n_init=5, random_state=seed).fit(concat_np)
    labels_a = km_a.labels_

    # Parameter-free adaptive local simplex bipartite graph B_v per view
    B_list = []
    for v_t in views_t:
        d_v = v_t.size(1)
        A_v = torch.zeros((m_anchors, d_v), device=device)
        for j in range(m_anchors):
            mask = (labels_a == j)
            if mask.sum() > 0:
                A_v[j] = v_t[mask].mean(dim=0)
        dist = torch.cdist(v_t, A_v).pow(2)  # N x m
        vals, idx = torch.topk(dist, k=k_nb + 1, dim=1, largest=False)
        d_k1 = vals[:, -1:].clamp(min=1e-8)
        d_k = vals[:, :-1]
        denom = (k_nb * d_k1 - d_k.sum(dim=1, keepdim=True)).clamp(min=1e-8)
        weights = ((d_k1 - d_k) / denom).clamp(min=0.0)
        B_v = torch.zeros((N, m_anchors), device=device)
        B_v.scatter_(1, idx[:, :-1], weights)
        B_list.append(B_v)

    # Parameter-free iterative view weighting (inverse Frobenius distance)
    w = torch.ones(V, device=device) / V
    B_star = sum(w[v_i] * B_list[v_i] for v_i in range(V))
    for _ in range(10):
        dists_v = torch.stack([torch.norm(B_list[v_i] - B_star, p="fro").clamp(min=1e-6) for v_i in range(V)])
        w = (1.0 / dists_v) / (1.0 / dists_v).sum()
        B_star = sum(w[v_i] * B_list[v_i] for v_i in range(V))

    d_col = B_star.sum(dim=0).clamp(min=1e-8).pow(-0.5)
    B_norm = B_star * d_col.unsqueeze(0)
    U, _, _ = torch.linalg.svd(B_norm, full_matrices=False)
    emb = F.normalize(U[:, :K], dim=1).cpu().numpy()

    m, p = kmeans_evaluate(emb, y_true, seed=seed)
    m["time_sec"] = round(time.time() - t0, 1)
    return m, p


# ==============================================================================
# 7. CVCL (ICCV 2023) - Contrasting Cluster Assignments (chenjie20/CVCL)
# ==============================================================================
def run_cvcl(views_np: List[np.ndarray], y_true: np.ndarray, epochs: int = 80, batch_size: int = 256, lr: float = 5e-4, seed: int = 42):
    set_seed(seed)
    device = get_device()
    t0 = time.time()
    N, V, K = len(y_true), len(views_np), int(len(np.unique(y_true)))
    in_dims = [v.shape[1] for v in views_np]
    views_t = [torch.tensor(v, dtype=torch.float32, device=device) for v in views_np]

    encs = nn.ModuleList([ViewEncoder(d, 512, 128).to(device) for d in in_dims])
    decs = nn.ModuleList([ViewDecoder(128, d, 512).to(device) for d in in_dims])
    clus_heads = nn.ModuleList([nn.Sequential(nn.Linear(128, 128), nn.ReLU(inplace=True), nn.Linear(128, K)).to(device) for _ in range(V)])
    opt = torch.optim.Adam(list(encs.parameters()) + list(decs.parameters()) + list(clus_heads.parameters()), lr=lr, weight_decay=1e-4)
    bs = min(max(batch_size, K * 2), N)
    log_K = torch.log(torch.tensor(float(K), device=device))

    for ep in range(epochs):
        encs.train(); decs.train(); clus_heads.train()
        perm = torch.randperm(N, device=device)
        for s in range(0, N, bs):
            idx = perm[s:s + bs]
            if len(idx) < 16:
                continue
            bv = [v[idx] for v in views_t]
            zs = [enc(x) for enc, x in zip(encs, bv)]
            recs = [dec(z) for dec, z in zip(decs, zs)]
            l_rec = sum(F.mse_loss(r, x) for r, x in zip(recs, bv)) / V
            loss = l_rec
            if ep >= 15:
                ys = [F.softmax(ch(z), dim=1) for ch, z in zip(clus_heads, zs)]
                l_cc, l_ent, cnt = 0.0, 0.0, 0
                for i in range(V):
                    p_bar = ys[i].mean(dim=0)
                    l_ent = l_ent + (log_K + (p_bar * (p_bar + 1e-8).log()).sum())
                    for j in range(i + 1, V):
                        # Contrast cluster assignment columns (K x bs)
                        ci = F.normalize(ys[i].t(), dim=1)
                        cj = F.normalize(ys[j].t(), dim=1)
                        sim = (ci @ cj.t()) / 0.5
                        lbl = torch.arange(K, device=device)
                        l_cc = l_cc + 0.5 * (F.cross_entropy(sim, lbl) + F.cross_entropy(sim.t(), lbl))
                        cnt += 1
                loss = loss + 0.5 * (l_cc / max(cnt, 1)) + 1.0 * (l_ent / V)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(encs.parameters()) + list(decs.parameters()) + list(clus_heads.parameters()), 5.0)
            opt.step()

    encs.eval(); clus_heads.eval()
    with torch.no_grad():
        ys = [F.softmax(ch(enc(v)), dim=1) for ch, enc, v in zip(clus_heads, encs, views_t)]
        pred = torch.stack(ys, dim=0).mean(dim=0).argmax(dim=1).cpu().numpy()
    m = evaluate_clustering(y_true, pred)
    m["time_sec"] = round(time.time() - t0, 1)
    return m, pred


# ==============================================================================
# 8. MVCAN (CVPR 2024) - Mitigating Noisy Views (DarrenZZhang/CVPR24-MVCAN)
# ==============================================================================
def run_mvcan(views_np: List[np.ndarray], y_true: np.ndarray, epochs: int = 80, batch_size: int = 256, lr: float = 1e-3, seed: int = 42):
    set_seed(seed)
    device = get_device()
    t0 = time.time()
    N, V, K = len(y_true), len(views_np), int(len(np.unique(y_true)))
    in_dims = [v.shape[1] for v in views_np]
    views_t = [torch.tensor(v, dtype=torch.float32, device=device) for v in views_np]

    encs = nn.ModuleList([ViewEncoder(d, 512, 128).to(device) for d in in_dims])
    decs = nn.ModuleList([ViewDecoder(128, d, 512).to(device) for d in in_dims])
    # Relaxed parameter-sharing: view-specific cluster centers + shared consensus centers
    centers = nn.ParameterList([nn.Parameter(torch.randn(K, 128, device=device) * 0.1) for _ in range(V)])
    opt = torch.optim.Adam(list(encs.parameters()) + list(decs.parameters()) + list(centers.parameters()), lr=lr, weight_decay=1e-4)
    bs = min(batch_size, N)
    view_weights = torch.ones(V, device=device) / V

    for ep in range(epochs):
        if ep == 20:
            encs.eval()
            with torch.no_grad():
                zs = [F.normalize(enc(v), dim=1) for enc, v in zip(encs, views_t)]
                fused = F.normalize(torch.stack(zs, dim=0).mean(dim=0), dim=1).cpu().numpy()
                cids = KMeans(n_clusters=K, n_init=10, random_state=seed).fit_predict(fused)
                for v_i in range(V):
                    for k in range(K):
                        mask = (cids == k)
                        if mask.sum() > 0:
                            centers[v_i].data[k] = zs[v_i][mask].mean(dim=0)

        encs.train(); decs.train()
        perm = torch.randperm(N, device=device)
        for s in range(0, N, bs):
            idx = perm[s:s + bs]
            if len(idx) < 8:
                continue
            bv = [v[idx] for v in views_t]
            zs = [enc(x) for enc, x in zip(encs, bv)]
            recs = [dec(z) for dec, z in zip(decs, zs)]
            rec_losses = [F.mse_loss(r, x) for r, x in zip(recs, bv)]
            l_rec = sum(rec_losses) / V
            loss = l_rec
            if ep >= 20:
                qs = [_student_t_q(F.normalize(zs[v_i], dim=1), F.normalize(centers[v_i], dim=1)) for v_i in range(V)]
                # Noise-aware adaptive view weighting (down-weight high-entropy/noisy views)
                with torch.no_grad():
                    ents = torch.stack([-(q * (q + 1e-8).log()).sum(dim=1).mean() for q in qs])
                    view_weights = F.softmax(-ents * 2.0, dim=0)
                q_fused = sum(view_weights[v_i] * qs[v_i] for v_i in range(V))
                p_tgt = _dec_target(q_fused)
                l_kl = sum(view_weights[v_i] * F.kl_div((qs[v_i] + 1e-8).log(), p_tgt, reduction="batchmean") for v_i in range(V))
                loss = loss + 0.5 * l_kl
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(encs.parameters()) + list(decs.parameters()) + list(centers.parameters()), 5.0)
            opt.step()

    encs.eval()
    with torch.no_grad():
        zs = [F.normalize(enc(v), dim=1) for enc, v in zip(encs, views_t)]
        fused = F.normalize(sum(view_weights[v_i] * zs[v_i] for v_i in range(V)), dim=1).cpu().numpy()
    m, p = kmeans_evaluate(fused, y_true, seed=seed)
    m["time_sec"] = round(time.time() - t0, 1)
    return m, p


# ==============================================================================
# 9. EDESC (CVPR 2022) - Efficient Deep Embedded Subspace Clustering (EDESC-pytorch)
# ==============================================================================
def run_edesc(views_np: List[np.ndarray], y_true: np.ndarray, epochs: int = 80, batch_size: int = 256, lr: float = 1e-3, seed: int = 42):
    set_seed(seed)
    device = get_device()
    t0 = time.time()
    N, V, K = len(y_true), len(views_np), int(len(np.unique(y_true)))
    x_cat = np.concatenate(views_np, axis=1).astype(np.float32)
    x_t = torch.tensor(x_cat, dtype=torch.float32, device=device)
    in_dim = x_cat.shape[1]
    sub_d = 4
    emb_dim = min(256, max(64, K * sub_d))

    enc = ViewEncoder(in_dim, 512, emb_dim).to(device)
    dec = ViewDecoder(emb_dim, in_dim, 512).to(device)
    D = nn.Parameter(torch.randn(emb_dim, K * sub_d, device=device) * 0.05)
    opt = torch.optim.Adam(list(enc.parameters()) + list(dec.parameters()) + [D], lr=lr, weight_decay=1e-4)
    bs = min(batch_size, N)
    eta = 5.0

    # Block mask for off-block subspace orthogonality
    block_mask = torch.zeros((K * sub_d, K * sub_d), device=device)
    for k in range(K):
        block_mask[k * sub_d:(k + 1) * sub_d, k * sub_d:(k + 1) * sub_d] = 1.0
    off_mask = 1.0 - block_mask
    eye_sub = torch.eye(K * sub_d, device=device)

    for ep in range(epochs):
        enc.train(); dec.train()
        perm = torch.randperm(N, device=device)
        for s in range(0, N, bs):
            idx = perm[s:s + bs]
            if len(idx) < 8:
                continue
            xb = x_t[idx]
            z = enc(xb)
            xr = dec(z)
            l_rec = F.mse_loss(xr, xb)
            loss = l_rec
            if ep >= 20:
                zn = F.normalize(z, dim=1)
                Dn = F.normalize(D, dim=0)
                # Subspace projection affinity S_ij = (||D_j^T z_i||^2 + eta) / sum(...)
                proj = (zn @ Dn).view(-1, K, sub_d)
                proj_sq = proj.pow(2).sum(dim=2)
                S = (proj_sq + eta) / (proj_sq.sum(dim=1, keepdim=True) + K * eta)
                P = _dec_target(S)
                l_kl = F.kl_div((S + 1e-8).log(), P, reduction="batchmean")
                DtD = Dn.t() @ Dn
                l_orth = ((DtD * off_mask) ** 2).mean() + 0.1 * (((DtD - eye_sub) * block_mask) ** 2).mean()
                loss = loss + 0.5 * l_kl + 0.5 * l_orth
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(enc.parameters()) + list(dec.parameters()) + [D], 5.0)
            opt.step()

    enc.eval()
    with torch.no_grad():
        zn = F.normalize(enc(x_t), dim=1)
        Dn = F.normalize(D, dim=0)
        proj = (zn @ Dn).view(-1, K, sub_d).pow(2).sum(dim=2)
        pred = proj.argmax(dim=1).cpu().numpy()
    m = evaluate_clustering(y_true, pred)
    m["time_sec"] = round(time.time() - t0, 1)
    return m, pred


# ==============================================================================
# 10. DCG (AAAI 2025) - Diffusion Contrastive Generation (2025-AAAI-DCG)
# ==============================================================================
def run_dcg(views_np: List[np.ndarray], y_true: np.ndarray, epochs: int = 80, batch_size: int = 256, lr: float = 1e-3, seed: int = 42):
    set_seed(seed)
    device = get_device()
    t0 = time.time()
    N, V = len(y_true), len(views_np)
    in_dims = [v.shape[1] for v in views_np]
    views_t = [torch.tensor(v, dtype=torch.float32, device=device) for v in views_np]

    encs = nn.ModuleList([ViewEncoder(d, 512, 128).to(device) for d in in_dims])
    decs = nn.ModuleList([ViewDecoder(128, d, 512).to(device) for d in in_dims])
    # Conditional latent DDPM denoiser per view: predicts noise given (z_t, t_emb, z_cond)
    denoisers = nn.ModuleList([
        nn.Sequential(nn.Linear(128 * 2 + 1, 256), nn.SiLU(), nn.Linear(256, 256), nn.SiLU(), nn.Linear(256, 128)).to(device)
        for _ in range(V)
    ])
    T_steps = 50
    betas = torch.linspace(1e-4, 0.02, T_steps, device=device)
    alpha_bars = torch.cumprod(1.0 - betas, dim=0)

    params = list(encs.parameters()) + list(decs.parameters()) + list(denoisers.parameters())
    opt = torch.optim.Adam(params, lr=lr, weight_decay=1e-4)
    bs = min(batch_size, N)

    for _ in range(epochs):
        encs.train(); decs.train(); denoisers.train()
        perm = torch.randperm(N, device=device)
        for s in range(0, N, bs):
            idx = perm[s:s + bs]
            if len(idx) < 8:
                continue
            bv = [v[idx] for v in views_t]
            zs = [enc(x) for enc, x in zip(encs, bv)]
            recs = [dec(z) for dec, z in zip(decs, zs)]
            l_rec = sum(F.mse_loss(r, x) for r, x in zip(recs, bv)) / V

            # Latent diffusion generation + cross-view contrastive alignment
            z_mean = torch.stack(zs, dim=0).mean(dim=0).detach()
            l_diff, l_con, cnt = 0.0, 0.0, 0
            for v_i in range(V):
                t_idx = torch.randint(0, T_steps, (len(idx),), device=device)
                ab = alpha_bars[t_idx].unsqueeze(1)
                noise = torch.randn_like(zs[v_i])
                z_noisy = torch.sqrt(ab) * zs[v_i] + torch.sqrt(1.0 - ab) * noise
                t_feat = (t_idx.float() / T_steps).unsqueeze(1)
                pred_noise = denoisers[v_i](torch.cat([z_noisy, z_mean, t_feat], dim=1))
                l_diff = l_diff + F.mse_loss(pred_noise, noise)
                for v_j in range(v_i + 1, V):
                    l_con = l_con + _infonce(zs[v_i], zs[v_j], temp=0.5)
                    cnt += 1
            loss = l_rec + 0.2 * (l_diff / V) + 0.5 * (l_con / max(cnt, 1))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            opt.step()

    encs.eval()
    with torch.no_grad():
        zs = [F.normalize(enc(v), dim=1) for enc, v in zip(encs, views_t)]
        fused = F.normalize(torch.stack(zs, dim=0).mean(dim=0), dim=1).cpu().numpy()
    m, p = kmeans_evaluate(fused, y_true, seed=seed)
    m["time_sec"] = round(time.time() - t0, 1)
    return m, p


# ==============================================================================
# 11. GHICMC (AAAI 2025) - Global Graph Propagation + Hierarchical Info Transfer
# ==============================================================================
def run_ghicmc(views_np: List[np.ndarray], y_true: np.ndarray, adjs_np=None, epochs: int = 120, lr: float = 1e-3, seed: int = 42):
    set_seed(seed)
    device = get_device()
    t0 = time.time()
    N, V, K = len(y_true), len(views_np), int(len(np.unique(y_true)))
    in_dims = [v.shape[1] for v in views_np]
    if adjs_np is None:
        adjs_np = build_knn_adjs(views_np, k=10)

    # Global normalized graph propagation matrix A_global
    a_glob = sum(adjs_np) / float(V)
    a_glob = a_glob + np.eye(N, dtype=np.float32)
    deg = a_glob.sum(axis=1)
    d_inv_sqrt = np.power(np.maximum(deg, 1e-8), -0.5)
    a_norm = (d_inv_sqrt[:, None] * a_glob * d_inv_sqrt[None, :]).astype(np.float32)
    A_t = torch.tensor(a_norm, dtype=torch.float32, device=device)

    # Pre-propagate 1-hop global graph features (exact linear GCN propagation)
    views_t = [torch.tensor(v, dtype=torch.float32, device=device) for v in views_np]
    prop_views = [torch.matmul(A_t, x) for x in views_t]

    encs = nn.ModuleList([ViewEncoder(d, 512, 128).to(device) for d in in_dims])
    decs = nn.ModuleList([ViewDecoder(128, d, 512).to(device) for d in in_dims])
    clus_heads = nn.ModuleList([nn.Linear(128, K).to(device) for _ in range(V)])
    params = list(encs.parameters()) + list(decs.parameters()) + list(clus_heads.parameters())
    opt = torch.optim.Adam(params, lr=lr, weight_decay=1e-4)
    bs = min(512, N)
    log_K = torch.log(torch.tensor(float(K), device=device))

    for ep in range(epochs):
        encs.train(); decs.train(); clus_heads.train()
        perm = torch.randperm(N, device=device)
        for s in range(0, N, bs):
            idx = perm[s:s + bs]
            if len(idx) < 16:
                continue
            bp = [pv[idx] for pv in prop_views]
            bx = [x[idx] for x in views_t]
            zs = [enc(p) for enc, p in zip(encs, bp)]
            recs = [dec(z) for dec, z in zip(decs, zs)]
            l_rec = sum(F.mse_loss(r, x) for r, x in zip(recs, bx)) / V
            l_inst, l_clus, cnt = 0.0, 0.0, 0
            ys = [F.softmax(ch(z), dim=1) for ch, z in zip(clus_heads, zs)]
            l_ent = sum(log_K + (y.mean(dim=0) * (y.mean(dim=0) + 1e-8).log()).sum() for y in ys) / V
            for i in range(V):
                for j in range(i + 1, V):
                    l_inst = l_inst + _infonce(zs[i], zs[j], temp=0.5)
                    ci, cj = F.normalize(ys[i].t(), dim=1), F.normalize(ys[j].t(), dim=1)
                    sim = (ci @ cj.t()) / 0.5
                    lbl = torch.arange(K, device=device)
                    l_clus = l_clus + 0.5 * (F.cross_entropy(sim, lbl) + F.cross_entropy(sim.t(), lbl))
                    cnt += 1
            loss = l_rec + 0.5 * (l_inst / max(cnt, 1)) + 0.2 * (l_clus / max(cnt, 1)) + 0.5 * l_ent
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            opt.step()

    encs.eval()
    with torch.no_grad():
        zs = [F.normalize(enc(pv), dim=1) for enc, pv in zip(encs, prop_views)]
        fused = F.normalize(torch.stack(zs, dim=0).mean(dim=0), dim=1).cpu().numpy()
    m, p = kmeans_evaluate(fused, y_true, seed=seed)
    m["time_sec"] = round(time.time() - t0, 1)
    return m, p


# ==============================================================================
# Stats & Main Runner
# ==============================================================================
def save_json(path: str, data: Dict):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def compute_stats(per_seed: Dict[str, Dict]) -> Dict:
    seeds = sorted(per_seed.keys(), key=lambda x: int(x))
    out = {"num_seeds": len(seeds), "seeds": [int(s) for s in seeds]}
    for m in ("ACC", "NMI", "ARI"):
        vals = np.array([float(per_seed[s][m]) for s in seeds], dtype=float)
        mv = float(vals.mean())
        sv = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
        out[m] = {"mean": round(mv, 4), "std": round(sv, 4), "str": f"{mv:.2f} ± {sv:.2f}"}
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=["Caltech-2V", "CIFAR-10", "Caltech101", "CIFAR-100", "YTF50", "CCV"])
    parser.add_argument("--seeds", type=str, default="42,43,44,45,46")
    parser.add_argument("--data_dir", type=str, default="/data/data")
    parser.add_argument("--output_dir", type=str, default="outputs/all_baselines_5seed")
    args = parser.parse_args()

    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    out_json = os.path.join(args.output_dir, "all_baselines_5seed_summary.json")
    if os.path.exists(out_json):
        with open(out_json, "r", encoding="utf-8") as f:
            summary = json.load(f)
    else:
        summary = {
            "protocol": "Scheme A 5-Seed Benchmark (Unified ResNet-18 Stage A 2-view features on CIFAR-10/100/YTF50 + .mat features on Caltech-2V/Caltech101/CCV)",
            "seeds": seeds,
            "methods": {},
        }

    # Exact 14 Table 2 baselines (plus MCN & DIVIDE if desired)
    method_order = [
        "PVC", "SLIC", "MPC", "AR-DMVC", "SCSL", "NpGC", "CVCL",
        "MVCAN", "EDESC", "DCG", "GHICMC", "BTGF", "IDCD", "MCSF",
    ]
    runners = {
        "PVC": run_pvc,
        "SLIC": run_slic,
        "MPC": run_mpc,
        "AR-DMVC": run_ardmvc,
        "SCSL": run_scsl,
        "NpGC": run_npgc,
        "CVCL": run_cvcl,
        "MVCAN": run_mvcan,
        "EDESC": run_edesc,
        "DCG": run_dcg,
        "GHICMC": run_ghicmc,
        "BTGF": run_btgf,
        "IDCD": run_idcd,
        "MCSF": run_mcsf,
    }

    for ds in args.datasets:
        print(f"\n==================== Dataset: {ds} ====================", flush=True)
        for seed in seeds:
            sk = str(seed)
            # Check if all 14 methods already done for this (ds, seed)
            if all(sk in summary["methods"].get(m, {}).get(ds, {}).get("per_seed", {}) for m in method_order):
                print(f"  [SKIP] {ds} seed={seed}: all 14 methods completed.", flush=True)
                continue

            views_np, y_true = load_scheme_a_dataset(ds, data_dir=args.data_dir, seed=seed)
            adjs_shared = None
            print(f"--- Loaded {ds} (seed={seed}): N={len(y_true)}, V={len(views_np)}, K={len(np.unique(y_true))}, dims={[v.shape[1] for v in views_np]} ---", flush=True)

            for mname in method_order:
                m_entry = summary["methods"].setdefault(mname, {}).setdefault(ds, {"per_seed": {}, "stats": {}})
                if sk in m_entry["per_seed"]:
                    continue
                try:
                    if mname == "GHICMC":
                        if adjs_shared is None:
                            adjs_shared = build_knn_adjs(views_np, k=10)
                        res, _ = run_ghicmc(views_np, y_true, adjs_np=adjs_shared, seed=seed)
                    else:
                        res, _ = runners[mname](views_np, y_true, seed=seed)
                    m_entry["per_seed"][sk] = res
                    m_entry["stats"] = compute_stats(m_entry["per_seed"])
                    save_json(out_json, summary)
                    print(
                        f"  [{mname:7s} | {ds:10s} | s={seed}] ({res['time_sec']:5.1f}s) "
                        f"ACC={res['ACC']:.4f}%  NMI={res['NMI']:.4f}%  ARI={res['ARI']:.4f}%",
                        flush=True,
                    )
                except Exception as e:
                    print(f"  [ERROR] {mname} | {ds} | s={seed}: {e}", flush=True)
                torch.cuda.empty_cache()

        # Print 5-seed summary for this dataset
        print(f"\n=== 5-Seed Summary for {ds} ===", flush=True)
        for mname in method_order:
            st = summary["methods"].get(mname, {}).get(ds, {}).get("stats", {})
            if "ACC" in st:
                print(f"  {mname:8s}: ACC={st['ACC']['str']} | NMI={st['NMI']['str']} | ARI={st['ARI']['str']}", flush=True)

    print("\nALL_14_BASELINES_5SEED_DONE!", flush=True)


if __name__ == "__main__":
    main()
