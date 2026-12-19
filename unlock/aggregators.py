"""MIL aggregators. All take a bag H (N, D) and return (logit, aux_loss, attn)."""
import torch, torch.nn as nn, torch.nn.functional as F


class Proj(nn.Module):
    """Shared input projection so every backbone dimension is comparable.

    `slide_norm` centres and scales each bag by its own statistics before the
    projection. A change of scanner or laboratory acts largely as a global
    offset in foundation-model embedding space, so removing the per-slide first
    and second moments is a cheap way to attenuate it.
    """
    def __init__(self, D, d=256, p=0.25, slide_norm=False):
        super().__init__()
        self.slide_norm = slide_norm
        self.net = nn.Sequential(nn.Linear(D, d), nn.ReLU(), nn.Dropout(p))
    def forward(self, h):
        if self.slide_norm:
            h = (h - h.mean(0, keepdim=True)) / (h.std(0, keepdim=True) + 1e-5)
        return self.net(h)


class MeanMIL(nn.Module):
    def __init__(self, D, d=256, **kw):
        super().__init__()
        self.proj = Proj(D, d, slide_norm=kw.get("slide_norm", False))
        self.head = nn.Linear(d, 1)
    def forward(self, h):
        z = self.proj(h); return self.head(z.mean(0, keepdim=True)).squeeze(), 0.0, None


class MaxMIL(nn.Module):
    def __init__(self, D, d=256, **kw):
        super().__init__()
        self.proj = Proj(D, d, slide_norm=kw.get("slide_norm", False))
        self.head = nn.Linear(d, 1)
    def forward(self, h):
        z = self.proj(h); return self.head(z.max(0, keepdim=True).values).squeeze(), 0.0, None


class ABMIL(nn.Module):
    """Ilse et al. 2018, non-gated (tanh) attention."""
    def __init__(self, D, d=256, a=128, gated=False, **kw):
        super().__init__()
        self.proj = Proj(D, d, slide_norm=kw.get("slide_norm", False)); self.gated = gated
        self.V = nn.Linear(d, a); self.U = nn.Linear(d, a) if gated else None
        self.w = nn.Linear(a, 1); self.head = nn.Linear(d, 1)
    def attn(self, z):
        e = torch.tanh(self.V(z))
        if self.gated: e = e * torch.sigmoid(self.U(z))
        return torch.softmax(self.w(e).squeeze(-1), 0)
    def forward(self, h):
        z = self.proj(h); a = self.attn(z)
        return self.head((a.unsqueeze(-1) * z).sum(0, keepdim=True)).squeeze(), 0.0, a


class GatedABMIL(ABMIL):
    def __init__(self, D, d=256, a=128, **kw):
        super().__init__(D, d, a, gated=True, **kw)


class CLAM_SB(nn.Module):
    """Lu et al. 2021, single-branch, with instance-level clustering loss."""
    def __init__(self, D, d=256, a=128, k=8, **kw):
        super().__init__()
        self.proj = Proj(D, d, slide_norm=kw.get("slide_norm", False)); self.k = k
        self.V = nn.Linear(d, a); self.U = nn.Linear(d, a); self.w = nn.Linear(a, 1)
        self.head = nn.Linear(d, 1); self.inst = nn.Linear(d, 2)
    def forward(self, h, y=None):
        z = self.proj(h)
        a = torch.softmax(self.w(torch.tanh(self.V(z)) * torch.sigmoid(self.U(z))).squeeze(-1), 0)
        s = (a.unsqueeze(-1) * z).sum(0, keepdim=True)
        aux = 0.0
        if self.training and y is not None:
            k = min(self.k, len(z) // 2)
            top = torch.topk(a, k).indices; bot = torch.topk(-a, k).indices
            logits = self.inst(torch.cat([z[top], z[bot]]))
            tgt = torch.cat([torch.full((k,), int(y), device=z.device),
                             torch.full((k,), 1 - int(y), device=z.device)]).long()
            aux = F.cross_entropy(logits, tgt)
        return self.head(s).squeeze(), aux, a


class TransMIL(nn.Module):
    """Shao et al. 2021: class token + self-attention layers + PPEG-style conv."""
    def __init__(self, D, d=256, heads=8, **kw):
        super().__init__()
        self.proj = Proj(D, d, slide_norm=kw.get("slide_norm", False))
        self.cls = nn.Parameter(torch.randn(1, d) * 0.02)
        self.l1 = nn.TransformerEncoderLayer(d, heads, d * 2, 0.1, batch_first=True, norm_first=True)
        self.l2 = nn.TransformerEncoderLayer(d, heads, d * 2, 0.1, batch_first=True, norm_first=True)
        self.ppeg = nn.Conv1d(d, d, 3, padding=1, groups=d)
        self.norm = nn.LayerNorm(d); self.head = nn.Linear(d, 1)
    def forward(self, h):
        z = self.proj(h)
        x = torch.cat([self.cls, z], 0).unsqueeze(0)
        x = self.l1(x)
        c, t = x[:, :1], x[:, 1:]
        t = t + self.ppeg(t.transpose(1, 2)).transpose(1, 2)
        x = self.l2(torch.cat([c, t], 1))
        return self.head(self.norm(x[:, 0])).squeeze(), 0.0, None


class DSMIL(nn.Module):
    """Li et al. 2021: critical instance + distance-weighted stream."""
    def __init__(self, D, d=256, **kw):
        super().__init__()
        self.proj = Proj(D, d, slide_norm=kw.get("slide_norm", False))
        self.inst = nn.Linear(d, 1)
        self.q = nn.Linear(d, 128); self.v = nn.Linear(d, d)
        self.head = nn.Linear(d, 1)
    def forward(self, h):
        z = self.proj(h)
        si = self.inst(z).squeeze(-1)
        m = si.argmax()
        Q, V = self.q(z), self.v(z)
        A = torch.softmax((Q @ Q[m]) / (Q.shape[1] ** 0.5), 0)
        b = (A.unsqueeze(-1) * V).sum(0, keepdim=True)
        return 0.5 * (self.head(b).squeeze() + si[m]), 0.0, A


class DTFD(nn.Module):
    """Zhang et al. 2022: pseudo-bags + two-tier distillation (AFS variant)."""
    def __init__(self, D, d=256, a=128, n_bags=4, **kw):
        super().__init__()
        self.proj = Proj(D, d, slide_norm=kw.get("slide_norm", False)); self.n_bags = n_bags
        self.V = nn.Linear(d, a); self.U = nn.Linear(d, a); self.w = nn.Linear(a, 1)
        self.t1 = nn.Linear(d, 1); self.t2 = nn.Linear(d, 1)
    def pool(self, z):
        a = torch.softmax(self.w(torch.tanh(self.V(z)) * torch.sigmoid(self.U(z))).squeeze(-1), 0)
        return (a.unsqueeze(-1) * z).sum(0), a
    def forward(self, h, y=None):
        z = self.proj(h)
        perm = (torch.randperm(len(z), device=z.device) if self.training
                else torch.arange(len(z), device=z.device))
        chunks = torch.chunk(perm, self.n_bags)
        feats, sub = [], []
        for c in chunks:
            f, _ = self.pool(z[c]); feats.append(f); sub.append(self.t1(f))
        F_ = torch.stack(feats)
        aux = 0.0
        if self.training and y is not None:
            s = torch.stack(sub).squeeze(-1)
            aux = F.binary_cross_entropy_with_logits(s, torch.full_like(s, float(y)))
        f2, a2 = self.pool(F_)
        return self.t2(f2).squeeze(), aux, a2


class PDAMIL(nn.Module):
    """Prototype-Distribution Aggregation MIL (PDA-MIL, Equations 1-3 of the paper).

    A foundation-model embedding space is semantically organised: patches of the
    same tissue phenotype fall close together. A single attention-weighted mean
    (ABMIL) keeps only a first-order summary of that space. PDA-MIL summarises a
    bag by three complementary views: (i) how the patches are DISTRIBUTED over K
    learned prototypes, (ii) the prototype-attended residual around each
    prototype, and (iii) the usual attention-pooled mean, then fuses them.
    """
    def __init__(self, D, d=256, a=128, K=16, tau=0.5, use_comp=True,
                 use_resid=True, use_attn=True, slide_norm=False, **kw):
        super().__init__()
        self.proj = Proj(D, d, slide_norm=slide_norm)
        self.K, self.tau = K, tau
        self.use_comp, self.use_resid, self.use_attn = use_comp, use_resid, use_attn
        self.C = nn.Parameter(torch.randn(K, d) * 0.05)
        self.V = nn.Linear(d, a); self.U = nn.Linear(d, a); self.w = nn.Linear(a, 1)
        self.pw = nn.Sequential(nn.Linear(d + 1, 64), nn.ReLU(), nn.Linear(64, 1))
        dim = (d if use_attn else 0) + (d if use_resid else 0) + (K if use_comp else 0)
        self.head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 1))
    def forward(self, h):
        z = self.proj(h)                                        # (N,d)
        zc = F.normalize(z, dim=-1); Cc = F.normalize(self.C, dim=-1)
        A = torch.softmax(zc @ Cc.t() / self.tau, dim=-1)        # (N,K) soft assignment
        parts, attn = [], None
        if self.use_attn:
            e = torch.tanh(self.V(z)) * torch.sigmoid(self.U(z))
            attn = torch.softmax(self.w(e).squeeze(-1), 0)
            parts.append((attn.unsqueeze(-1) * z).sum(0))        # attention mean
        if self.use_resid:
            m = A.sum(0).clamp_min(1e-6)                         # (K,)
            Vk = (A.t() @ z) / m.unsqueeze(-1) - self.C          # (K,d) VLAD residual
            Vk = F.normalize(Vk, dim=-1)                         # intra-normalisation
            pk = (m / len(z)).unsqueeze(-1)                      # prototype mass
            wk = torch.softmax(self.pw(torch.cat([Vk, pk], -1)).squeeze(-1), 0)
            parts.append((wk.unsqueeze(-1) * Vk).sum(0))         # prototype-attended residual
        if self.use_comp:
            parts.append(A.mean(0))                              # composition histogram
        s = torch.cat(parts).unsqueeze(0)
        return self.head(s).squeeze(), 0.0, attn


REGISTRY = {
    "mean": MeanMIL, "max": MaxMIL, "abmil": ABMIL, "gabmil": GatedABMIL,
    "clamsb": CLAM_SB, "transmil": TransMIL, "dsmil": DSMIL, "dtfd": DTFD,
    "pdamil": PDAMIL,
}
NEEDS_Y = {"clamsb", "dtfd"}
