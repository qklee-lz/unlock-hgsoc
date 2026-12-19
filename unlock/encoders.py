"""Backbone registry: pathology foundation models + general-vision models.

Each loader returns (model, meta) with meta = dict(dim, size, mean, std).
Pre-processing runs on the GPU from the same raw uint8 256x256 crops for every
backbone; crops are resized to each model's input size.
"""
import torch, torch.nn as nn, timm

IMNET_MEAN, IMNET_STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def _meta(dim, size=224, mean=None, std=None):
    return dict(dim=dim, size=size, mean=mean or IMNET_MEAN, std=std or IMNET_STD)


class TokenPool(nn.Module):
    """CLS / mean / concat pooling over a ViT token sequence."""
    def __init__(self, m, mode="cls", n_prefix=1):
        super().__init__(); self.m, self.mode, self.n = m, mode, n_prefix
    def forward(self, x):
        o = self.m.forward_features(x) if hasattr(self.m, "forward_features") else self.m(x)
        if o.ndim == 2:
            return o
        cls, patches = o[:, 0], o[:, self.n:]
        if self.mode == "cls":     return cls
        if self.mode == "mean":    return patches.mean(1)
        if self.mode == "clsmean": return torch.cat([cls, patches.mean(1)], -1)
        raise ValueError(self.mode)


# ------------------------------------------------------------- loaders -----
def load_uni():
    m = timm.create_model("hf-hub:MahmoodLab/UNI", pretrained=True,
                          init_values=1e-5, dynamic_img_size=True)
    return m, _meta(1024)


def load_uni2():
    kw = dict(img_size=224, patch_size=14, depth=24, num_heads=24, init_values=1e-5,
              embed_dim=1536, mlp_ratio=2.66667 * 2, num_classes=0, no_embed_class=True,
              mlp_layer=timm.layers.SwiGLUPacked, act_layer=torch.nn.SiLU,
              reg_tokens=8, dynamic_img_size=True)
    m = timm.create_model("hf-hub:MahmoodLab/UNI2-h", pretrained=True, **kw)
    return m, _meta(1536)


def load_gigapath():
    m = timm.create_model("hf_hub:prov-gigapath/prov-gigapath", pretrained=True)
    return m, _meta(1536)


def load_virchow2():
    m = timm.create_model("hf-hub:paige-ai/Virchow2", pretrained=True,
                          mlp_layer=timm.layers.SwiGLUPacked, act_layer=torch.nn.SiLU)
    # 1 class token + 4 register tokens
    return TokenPool(m, "clsmean", n_prefix=5), _meta(2560, 224, [0.485, 0.456, 0.406],
                                                      [0.229, 0.224, 0.225])


def load_hoptimus():
    m = timm.create_model("hf-hub:bioptimus/H-optimus-0", pretrained=True,
                          init_values=1e-5, dynamic_img_size=False)
    return m, _meta(1536, 224, [0.707223, 0.578729, 0.703617],
                    [0.211883, 0.230117, 0.177517])


def load_timm(name, dim):
    def f():
        m = timm.create_model(name, pretrained=True, num_classes=0)
        c = timm.data.resolve_data_config({}, model=m)
        return m, _meta(dim, c["input_size"][-1], list(c["mean"]), list(c["std"]))
    return f


def load_hf(repo, dim, pool="cls"):
    def f():
        from transformers import AutoModel, AutoImageProcessor
        m = AutoModel.from_pretrained(repo, trust_remote_code=True)
        try:
            p = AutoImageProcessor.from_pretrained(repo, trust_remote_code=True)
            mean, std = list(p.image_mean), list(p.image_std)
            size = (p.size.get("height", p.size.get("shortest_edge", 224))
                    if isinstance(p.size, dict) else 224)
        except Exception:
            mean, std, size = IMNET_MEAN, IMNET_STD, 224

        class Wrap(nn.Module):
            def __init__(self, m): super().__init__(); self.m = m
            def forward(self, x):
                h = self.m(pixel_values=x).last_hidden_state
                if pool == "cls":     return h[:, 0]
                if pool == "mean":    return h[:, 1:].mean(1)
                if pool == "clsmean": return torch.cat([h[:, 0], h[:, 1:].mean(1)], -1)
                raise ValueError(pool)
        return Wrap(m), _meta(dim, size, mean, std)
    return f


# key -> (group, display name, loader)
REGISTRY = {
    # ---- pathology foundation models --------------------------------------
    "uni":       ("pathology", "UNI (ViT-L/16, 100k WSI)",      load_uni),
    "uni2":      ("pathology", "UNI2-h (ViT-H/14, 350k WSI)",   load_uni2),
    "gigapath":  ("pathology", "Prov-GigaPath (ViT-G/14)",      load_gigapath),
    "virchow2":  ("pathology", "Virchow2 (ViT-H/14, 3.1M WSI)", load_virchow2),
    "hoptimus":  ("pathology", "H-optimus-0 (ViT-G/14)",        load_hoptimus),
    "phikonv2":  ("pathology", "Phikon-v2 (ViT-L/16)",          load_hf("owkin/phikon-v2", 1024, "cls")),
    "phikon":    ("pathology", "Phikon (ViT-B/16)",             load_hf("owkin/phikon", 768, "cls")),
    "midnight":  ("pathology", "Midnight-12k (ViT-g/14)",       load_hf("kaiko-ai/midnight", 3072, "clsmean")),
    "lunit":     ("pathology", "Lunit-DINO (ViT-S/16)",         load_timm("hf_hub:1aurent/vit_small_patch16_224.lunit_dino", 384)),
    # ---- general-vision models, natural-image weights ----------------------
    "resnet50":  ("general", "ResNet-50 (IN-1k)",     load_timm("resnet50.tv_in1k", 2048)),
    "convnext":  ("general", "ConvNeXt-B (IN-22k)",   load_timm("convnext_base.fb_in22k_ft_in1k", 1024)),
    "vitb":      ("general", "ViT-B/16 (IN-21k)",     load_timm("vit_base_patch16_224.augreg2_in21k_ft_in1k", 768)),
    "swin":      ("general", "Swin-B (IN-22k)",       load_timm("swin_base_patch4_window7_224.ms_in22k_ft_in1k", 1024)),
    "dinov1":    ("general", "DINO (ViT-S/16)",       load_timm("vit_small_patch16_224.dino", 384)),
    "dinov2":    ("general", "DINOv2 (ViT-B/14)",     load_timm("vit_base_patch14_dinov2.lvd142m", 768)),
    "mambaout":  ("general", "MambaOut-B (IN-1k)",    load_timm("mambaout_base.in1k", 3072)),
}
