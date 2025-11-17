import torch

def pfa_from_updates(updates: torch.Tensor,
                     epsilons: torch.Tensor,
                     k: int = 1) -> torch.Tensor:
    """
    大规模模型下的 PFA 实现：不显式构造 p×p 的 Σ，利用 rank-1 结构解析计算投影。

    参数：
        updates: [K, p]，每个客户端的 Δx^m
        epsilons: [K]，每个客户端的 ε_m
        k: 仍然保留接口，但当前实现相当于 k=1（和论文中算法 3 一致）

    返回：
        delta_global: [p]，聚合后的 Δx̄
    """
    device = updates.device
    dtype = updates.dtype

    K, p = updates.shape
    epsilons = epsilons.to(device=device, dtype=dtype)

    # 1) public / private 划分（这里用 epsilon 的中位数）
    threshold = torch.median(epsilons)
    public_mask = epsilons >= threshold
    private_mask = ~public_mask

    num_pub = public_mask.sum().item()
    num_pri = private_mask.sum().item()

    # 任一类为空 -> 退化为加权平均 WeiAvg
    if num_pub == 0 or num_pri == 0:
        W = epsilons / epsilons.sum()
        delta_global = (W.unsqueeze(1) * updates).sum(dim=0)
        print("[PFA] public 或 private 数量为 0，本轮退化为加权平均 WeiAvg。")
        return delta_global

    public_updates = updates[public_mask]    # [m_pub, p]
    private_updates = updates[private_mask]  # [m_pri, p]
    eps_pub = epsilons[public_mask]          # [m_pub]
    eps_pri = epsilons[private_mask]         # [m_pri]

    # ---- Step 2: Δx̄(pub) ----
    W_pub = eps_pub / eps_pub.sum()
    delta_pub = (W_pub.unsqueeze(1) * public_updates).sum(dim=0)   # [p]

    # ---- Step 5: Δx̄(pri) ----
    W_pri = eps_pri / eps_pri.sum()
    delta_pri = (W_pri.unsqueeze(1) * private_updates).sum(dim=0)  # [p]

    # ---- rank-1 投影：Δx̂(pri) = proj_{span(Δx̄(pub))}(Δx̄(pri)) ----
    # 避免除 0
    norm2_pub = (delta_pub * delta_pub).sum()
    if norm2_pub.item() == 0.0:
        # 若公共更新全为 0，则无法定义方向，退化为 WeiAvg
        W = epsilons / epsilons.sum()
        delta_global = (W.unsqueeze(1) * updates).sum(dim=0)
        print("[PFA] Δx̄(pub) 为零向量，本轮退化为加权平均 WeiAvg。")
        return delta_global

    # α = (Δx̄(pub)^T Δx̄(pri)) / ||Δx̄(pub)||^2
    alpha = (delta_pub * delta_pri).sum() / norm2_pub
    delta_pri_proj = alpha * delta_pub    # [p]

    # ---- Step 7–8: 组合 public / private ----
    sum_eps_pub = eps_pub.sum()
    sum_eps_pri = eps_pri.sum()
    sum_eps_all = sum_eps_pub + sum_eps_pri

    delta_global = (sum_eps_pub / sum_eps_all) * delta_pub \
                 + (sum_eps_pri / sum_eps_all) * delta_pri_proj

    return delta_global
