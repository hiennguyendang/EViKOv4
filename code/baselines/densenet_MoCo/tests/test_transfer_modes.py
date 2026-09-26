from collections import OrderedDict

import torch
import torch.nn as nn

import densenet_MoCo.transfer as transfer_module


class TinyFeatureEncoder(nn.Module):
    feature_dim = 4

    def __init__(self, **kwargs):
        super().__init__()
        self.backbone = nn.Module()
        self.backbone.features = nn.Sequential(OrderedDict([
            ("conv1", nn.Conv3d(1, 1, kernel_size=1)),
            ("denseblock1", nn.Sequential(nn.Conv3d(1, 1, kernel_size=1))),
            ("transition1", nn.Conv3d(1, 1, kernel_size=1)),
            ("denseblock2", nn.Sequential(nn.Conv3d(1, 1, kernel_size=1))),
            ("norm5", nn.BatchNorm3d(1)),
        ]))

    def forward_features(self, x):
        return torch.zeros(x.shape[0], self.feature_dim, device=x.device)


def _checkpoint(path):
    encoder = TinyFeatureEncoder()
    torch.save({
        "method": "moco_v2_encoder_q",
        "encoder_q": encoder.state_dict(),
    }, path)


def test_transfer_modes_control_trainable_parameters(tmp_path, monkeypatch):
    monkeypatch.setattr(transfer_module, "DenseNetFeatureEncoder", TinyFeatureEncoder)
    checkpoint = tmp_path / "encoder_q_only.pt"
    _checkpoint(checkpoint)

    frozen = transfer_module.SSLDenseNetTransfer(str(checkpoint), mode="frozen")
    assert all(not p.requires_grad for p in frozen.encoder.parameters())
    assert all(p.requires_grad for p in frozen.classifier.parameters())

    partial = transfer_module.SSLDenseNetTransfer(str(checkpoint), mode="partial")
    trainable = {
        name for name, parameter in partial.named_parameters() if parameter.requires_grad
    }
    assert "classifier.weight" in trainable
    assert any(name.startswith("encoder.backbone.features.denseblock2") for name in trainable)
    assert "encoder.backbone.features.denseblock1.0.weight" not in trainable

    full = transfer_module.SSLDenseNetTransfer(str(checkpoint), mode="full")
    assert all(p.requires_grad for p in full.encoder.parameters())
