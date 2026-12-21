from typing import List
import torch
import torch.nn.functional as F


def _symmetric_kl(p: torch.Tensor, q: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    p = p.clamp(min=eps)
    q = q.clamp(min=eps)
    kl_pq = (p * (p.log() - q.log())).sum(dim=-1)
    kl_qp = (q * (q.log() - p.log())).sum(dim=-1)
    return kl_pq + kl_qp


def _hybrid_distance(p: torch.Tensor, q: torch.Tensor, lam: float) -> torch.Tensor:
    # 这里 E[p] 即为概率向量本身
    mean_term = ((p - q) ** 2).sum(dim=-1)
    sym_kl = _symmetric_kl(p, q)
    return lam * mean_term + (1.0 - lam) * sym_kl


def loss_feature_contrastive(feats: List[torch.Tensor], tau_h: float = 0.2) -> torch.Tensor:
    # feats: list[V] of [N, D]
    V = len(feats)
    N = feats[0].size(0)
    feats = [F.normalize(f.float(), dim=1) for f in feats]

    total = 0.0
    count = 0
    for v in range(V):
        for v2 in range(V):
            if v == v2:
                continue
            f1 = feats[v]  # [N, D]
            f2 = feats[v2]  # [N, D]
            logits = (f1 @ f2.t()) / tau_h  # [N, N]
            labels = torch.arange(N, device=f1.device)
            loss = F.cross_entropy(logits, labels)
            total = total + loss
            count += 1
    return total / max(count, 1)


def loss_denoised_supcon(
    feats: List[torch.Tensor],
    pseudo: torch.Tensor,
    sample_weights: torch.Tensor = None,
    tau_h: float = 0.2,
    supcon_gamma: float = 0.5,
    gate_quantile: float = 0.5,
) -> torch.Tensor:
    """不确定性去噪版有监督对比学习 (Denoised SupCon):
    - 同图跨视图对 (i, i) 始终作为正样本（权重 1.0）；
    - 同伪标签跨样本对 (i, j) (j != i, y_i == y_j):
      * 当提供 sample_weights (EMDUP) 时，仅当两端均属于高置信子集 (>= quantile) 才拉近，
        并以 sqrt(w_i * w_j) 加权，同时将这些高置信同类对从负样本分母中屏蔽（消除假负样本冲突）；
      * 当 sample_weights 为 None (w/o Denoising) 时，对所有同伪标签样本对等权拉近并屏蔽负样本。
    """
    V = len(feats)
    N = feats[0].size(0)
    device = feats[0].device
    feats_f = [F.normalize(f.float(), dim=1) for f in feats]

    eye = torch.eye(N, device=device, dtype=torch.bool)
    same_cls = (pseudo.unsqueeze(1) == pseudo.unsqueeze(0)) & (~eye)

    if sample_weights is None:
        conf_pair = same_cls
        pos_w = eye.float() + supcon_gamma * conf_pair.float()
    else:
        w = sample_weights.float().detach()
        thresh = torch.quantile(w, gate_quantile)
        high_conf = w >= thresh
        conf_pair = same_cls & high_conf.unsqueeze(1) & high_conf.unsqueeze(0)
        pair_w = torch.sqrt((w.unsqueeze(1) * w.unsqueeze(0)).clamp(min=1e-8))
        if conf_pair.any():
            pair_w = pair_w / (pair_w[conf_pair].mean() + 1e-8)
        pos_w = eye.float() + supcon_gamma * conf_pair.float() * pair_w

    # 负样本掩码：排除自身 (eye) 以及高置信同类假负样本 (conf_pair)
    neg_mask = (~eye) & (~conf_pair)

    total = 0.0
    count = 0
    for v in range(V):
        for v2 in range(V):
            if v == v2:
                continue
            sim = (feats_f[v] @ feats_f[v2].t()) / tau_h  # [N, N]
            # 数值稳定：按行减去最大值
            sim_max = sim.max(dim=1, keepdim=True).values.detach()
            exp_sim = torch.exp(sim - sim_max)  # [N, N]

            # 每个锚点 i 的负样本分母和
            neg_sum = (exp_sim * neg_mask.float()).sum(dim=1, keepdim=True)  # [N, 1]
            # 对每个正样本对 (i, j)，损失 = -log(exp(s_ij) / (exp(s_ij) + neg_sum_i)) >= 0
            log_prob = (sim - sim_max) - torch.log(exp_sim + neg_sum + 1e-8)
            pos_mask = eye | conf_pair
            loss_i = -(pos_w * log_prob * pos_mask.float()).sum(dim=1) / (pos_w.sum(dim=1) + 1e-8)
            total = total + loss_i.mean()
            count += 1
    return total / max(count, 1)


def loss_refinement(dists: List[torch.Tensor], fused: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    # dists: list[V] of [N, K]; fused: [N, K]; weights: [N, V]
    N, K = fused.shape
    V = len(dists)
    fused = fused.clamp(min=1e-8)
    total = 0.0
    for v in range(V):
        pv = dists[v].clamp(min=1e-8)
        wv = weights[:, v]
        kl = (pv * (pv.log() - fused.log())).sum(dim=1)  # KL(pv||fused)
        total = total + (wv * kl).mean()
    return total / max(V, 1)


def loss_distributional_contrastive(
    dists: List[torch.Tensor], lam_hybrid: float, tau_p: float, denom_sample: int = 128
) -> torch.Tensor:
    # 采样近似分母以降低复杂度：对 j 随机采样至多 denom_sample 个索引
    V = len(dists)
    N, K = dists[0].shape
    device = dists[0].device
    total = 0.0
    # 预生成采样索引
    if denom_sample >= N:
        sample_idx = torch.arange(N, device=device)
    else:
        sample_idx = torch.randperm(N, device=device)[:denom_sample]

    for i in range(N):
        # numerator: sum_{v != v'} sim(p_i^v, p_i^{v'})
        num = 0.0
        for v in range(V):
            for v2 in range(V):
                if v == v2:
                    continue
                dij = _hybrid_distance(dists[v][i:i+1], dists[v2][i:i+1], lam_hybrid)  # [1]
                sim = torch.exp(-dij / tau_p)
                num = num + sim.squeeze(0)

        # denominator: sum_{v, v', j∈sample}
        den = 0.0
        for v in range(V):
            for v2 in range(V):
                pj = dists[v2][sample_idx]  # [S, K]
                pi = dists[v][i:i+1].expand_as(pj)  # [S, K]
                dij = _hybrid_distance(pi, pj, lam_hybrid)  # [S]
                den = den + torch.exp(-dij / tau_p).sum()

        loss_i = -torch.log(num / (den + 1e-8) + 1e-8)
        total = total + loss_i
    return total / N


def _dirichlet_kl(alpha: torch.Tensor, beta: torch.Tensor) -> torch.Tensor:
    """KL(Dir(alpha)||Dir(beta)) along the last dimension.
    alpha, beta: [..., K]
    Returns: [...]
    """
    alpha = alpha.float()
    beta = beta.float()
    sum_alpha = alpha.sum(dim=-1)
    sum_beta = beta.sum(dim=-1)
    term1 = torch.lgamma(sum_alpha) - torch.lgamma(sum_beta)
    term2 = torch.lgamma(beta).sum(dim=-1) - torch.lgamma(alpha).sum(dim=-1)
    dig_alpha = torch.digamma(alpha)
    dig_sum_alpha = torch.digamma(sum_alpha).unsqueeze(-1)
    term3 = ((alpha - beta) * (dig_alpha - dig_sum_alpha)).sum(dim=-1)
    return term1 + term2 + term3


def _symmetric_dirichlet_kl(alpha: torch.Tensor, beta: torch.Tensor) -> torch.Tensor:
    return _dirichlet_kl(alpha, beta) + _dirichlet_kl(beta, alpha)


def loss_distributional_contrastive_plus(
    dists: List[torch.Tensor],
    alphas_list: List[torch.Tensor],
    lam_prob: float,
    lam_dirichlet: float = 0.5,
    lam_conc: float = 0.2,
    tau_p: float = 0.5,
    denom_sample: int = 128,
    w_epist: torch.Tensor = None,
    min_w: float = 0.3,
) -> torch.Tensor:
    """分布级对比（增强版，向量化实现）：同时考虑概率距离、Dirichlet散度与浓度差，并用 epistemic 权重门控贡献。
    - dists: list[V] of [N, K] 概率
    - alphas_list: list[V] of [N, K] Dirichlet 参数
    - w_epist: [N, V] epistemic 权重（越大代表越可靠）
    """
    V = len(dists)
    N, K = dists[0].shape
    device = dists[0].device
    dists_f = [d.float() for d in dists]
    alphas_f = [a.float() for a in alphas_list]
    if w_epist is None:
        w_epist_f = torch.ones((N, V), device=device, dtype=torch.float32)
    else:
        w_epist_f = w_epist.float()

    # 采样索引
    if denom_sample >= N:
        sample_idx = torch.arange(N, device=device)
    else:
        sample_idx = torch.randperm(N, device=device)[:denom_sample]

    S_all = [a.sum(dim=-1) for a in alphas_f]  # list[V] of [N]

    # numerator: sum_{v != v'} weighted sim, shape [N]
    num = torch.zeros(N, device=device, dtype=torch.float32)
    for v in range(V):
        for v2 in range(V):
            if v == v2:
                continue
            d_prob = _hybrid_distance(dists_f[v], dists_f[v2], lam_prob)  # [N]
            d_dir = _symmetric_dirichlet_kl(alphas_f[v], alphas_f[v2])  # [N]
            d_S = (S_all[v] - S_all[v2]).abs() / float(K)  # [N]
            D = lam_prob * d_prob + lam_dirichlet * d_dir + lam_conc * d_S
            w = torch.clamp(w_epist_f[:, v] * w_epist_f[:, v2], min=min_w, max=1.0).detach()
            num = num + w * torch.exp(-D / tau_p)

    # denominator: sum_{v, v', j in sample}, shape [N]
    den = torch.zeros(N, device=device, dtype=torch.float32)
    for v in range(V):
        pi_prob = dists_f[v].unsqueeze(1)  # [N, 1, K]
        ai = alphas_f[v].unsqueeze(1)  # [N, 1, K]
        Si = S_all[v].unsqueeze(1)  # [N, 1]
        for v2 in range(V):
            pj_prob = dists_f[v2][sample_idx].unsqueeze(0)  # [1, S, K]
            aj = alphas_f[v2][sample_idx].unsqueeze(0)  # [1, S, K]
            Sj = S_all[v2][sample_idx].unsqueeze(0)  # [1, S]
            d_prob = _hybrid_distance(pi_prob, pj_prob, lam_prob)  # [N, S]
            d_dir = _symmetric_dirichlet_kl(ai, aj)  # [N, S]
            d_S = (Si - Sj).abs() / float(K)  # [N, S]
            D = lam_prob * d_prob + lam_dirichlet * d_dir + lam_conc * d_S
            den = den + torch.exp(-D / tau_p).sum(dim=1)

    loss = -torch.log(num / (den + 1e-8) + 1e-8)
    return loss.mean()


def _kl_dirichlet_uniform(alpha: torch.Tensor) -> torch.Tensor:
    # KL(Dir(alpha)||Dir(1)) per sample
    alpha = alpha.float()
    K = alpha.size(1)
    sum_alpha = alpha.sum(dim=1)
    lgamma_sum = torch.lgamma(sum_alpha)
    lgamma_alpha = torch.lgamma(alpha).sum(dim=1)
    # for uniform prior, sum lgamma(1) = 0, lgamma(sum beta) = lgamma(K)
    term1 = lgamma_sum - lgamma_alpha - torch.lgamma(torch.tensor(float(K), device=alpha.device))
    digamma_alpha = torch.digamma(alpha)
    digamma_sum = torch.digamma(sum_alpha)
    term2 = ((alpha - 1) * (digamma_alpha - digamma_sum.unsqueeze(1))).sum(dim=1)
    return term1 + term2


def loss_evidence(
    alphas_list: List[torch.Tensor],
    pseudo: torch.Tensor,
    num_classes: int,
    sample_weights: torch.Tensor = None,
    kl_weight: float = 0.05,
) -> torch.Tensor:
    """标准 EDL 损失 (Sensoy et al., NeurIPS 2018):
    - 主项: Type-II 最大似然期望交叉熵 psi(S) - psi(alpha_y)，对证据总量 S 敏感，使干净样本自然累积高证据；
    - 正则项: 仅惩罚非目标类误导证据的 Dirichlet KL: KL(Dir(alpha_tilde) || Dir(1))，
      其中 alpha_tilde = y + (1 - y) * alpha，使错标/冲突样本的证据自然收缩到均匀先验（高不确定性）。
    """
    y_onehot = F.one_hot(pseudo, num_classes=num_classes).float()
    total = 0.0
    for alpha in alphas_list:
        alpha = alpha.float()
        S = alpha.sum(dim=1, keepdim=True)
        edl_ce = (y_onehot * (torch.digamma(S) - torch.digamma(alpha))).sum(dim=1)  # [N]
        alpha_tilde = y_onehot + (1.0 - y_onehot) * alpha
        kl_reg = _kl_dirichlet_uniform(alpha_tilde)  # [N]
        per_sample = edl_ce + kl_weight * kl_reg
        if sample_weights is not None:
            total = total + (sample_weights.float() * per_sample).mean()
        else:
            total = total + per_sample.mean()
    return total / max(len(alphas_list), 1)