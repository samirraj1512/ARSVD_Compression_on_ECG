"""
Pure PyTorch XResNet1d101.
Matches state_dict from helme/ecg_ptbxl_benchmarking exactly.
No fastai dependency required.

Architecture: XResNet-101 for 1D time-series (ECG).
Default build: 12-lead input, 71-class head (all SCP codes).
Call replace_head(5) to switch to superdiagnostic 5-class task.
"""
import torch, torch.nn as nn


class AdaptiveConcatPool1d(nn.Module):
    """Concat adaptive max pool and avg pool along channel dim."""
    def __init__(self):
        super().__init__()
        self.ap = nn.AdaptiveAvgPool1d(1)
        self.mp = nn.AdaptiveMaxPool1d(1)
    def forward(self, x):
        return torch.cat([self.mp(x), self.ap(x)], dim=1)


def _conv_layer(ni, nf, ks=3, stride=1, act=True):
    """Conv1d → BN1d [→ ReLU].  Matches ConvLayer(bn_1st=True) in benchmark."""
    layers = [
        nn.Conv1d(ni, nf, ks, stride=stride, padding=ks // 2, bias=False),
        nn.BatchNorm1d(nf),
    ]
    if act:
        layers.append(nn.ReLU(inplace=True))
    return nn.Sequential(*layers)


class ResBlock1d(nn.Module):
    """
    Bottleneck block with expansion=4.
    Replicates convs / convpath / idpath naming for exact checkpoint compat.
    convpath wraps convs (same object) — both appear in state_dict.
    """
    def __init__(self, ni, nf, stride=1, ks=5):
        super().__init__()
        ni_e, nf_e, nh = ni * 4, nf * 4, nf          # nh = bottleneck width

        self.convs = nn.Sequential(
            _conv_layer(ni_e, nh,   ks=1,  act=True),          # 1×1 expand
            _conv_layer(nh,   nh,   ks=ks, stride=stride, act=True),  # spatial
            _conv_layer(nh,   nf_e, ks=1,  act=False),         # 1×1 project
        )
        # MUST share object so state_dict keys convs.* and convpath.0.* align
        self.convpath = nn.Sequential(self.convs)

        idpath = []
        if ni_e != nf_e:
            idpath.append(_conv_layer(ni_e, nf_e, ks=1, act=False))
        if stride != 1:
            idpath.insert(0, nn.AvgPool1d(2, ceil_mode=True))   # pool first
        self.idpath = nn.Sequential(*idpath)

        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.convpath(x) + self.idpath(x))


def _make_layer(ni, nf, n_blocks, stride, ks=5):
    return nn.Sequential(*[
        ResBlock1d(ni=ni if i == 0 else nf,
                   nf=nf,
                   stride=stride if i == 0 else 1,
                   ks=ks)
        for i in range(n_blocks)
    ])


class XResNet1d101(nn.Sequential):
    """
    xresnet1d101  —  expansion=4, layers=[3,4,23,3].
    block_szs before expansion: [16, 64, 64, 64, 64]
    Backbone output features: 64*4 = 256  →  512 after concat-pool.
    """
    def __init__(self, input_channels=12, num_classes=71):
        head = nn.Sequential(
            AdaptiveConcatPool1d(),      # 0
            nn.Flatten(),                # 1
            nn.BatchNorm1d(512),         # 2
            nn.Dropout(0.25),            # 3
            nn.Linear(512, 128),         # 4
            nn.ReLU(inplace=True),       # 5
            nn.BatchNorm1d(128),         # 6
            nn.Dropout(0.5),             # 7
            nn.Linear(128, num_classes), # 8  ← replace for fine-tune
        )
        super().__init__(
            _conv_layer(input_channels, 32, ks=5, stride=2),   # 0  stem
            _conv_layer(32, 32, ks=5, stride=1),                # 1  stem
            _conv_layer(32, 64, ks=5, stride=1),                # 2  stem
            nn.MaxPool1d(3, stride=2, padding=1),               # 3  pool
            _make_layer(16, 64, n_blocks=3,  stride=1),         # 4  blocks
            _make_layer(64, 64, n_blocks=4,  stride=2),         # 5  blocks
            _make_layer(64, 64, n_blocks=23, stride=2),         # 6  blocks
            _make_layer(64, 64, n_blocks=3,  stride=2),         # 7  blocks
            head,                                               # 8  head
        )

    def replace_head(self, num_classes):
        """Swap final Linear for fine-tuning on a new number of classes."""
        self[-1][8] = nn.Linear(128, num_classes)
        nn.init.kaiming_normal_(self[-1][8].weight)
        nn.init.zeros_(self[-1][8].bias)

    def freeze_backbone(self):
        for p in self[:-1].parameters():
            p.requires_grad = False

    def unfreeze_all(self):
        for p in self.parameters():
            p.requires_grad = True
