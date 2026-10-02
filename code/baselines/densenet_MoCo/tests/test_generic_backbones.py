import torch

from densenet_MoCo.src.backbones import build_feature_encoder, normalize_backbone
from densenet_MoCo.src.model import MoCoV2


def test_backbone_aliases_are_stable():
    assert normalize_backbone("densenet") == "densenet121"
    assert normalize_backbone("resnet") == "resnet18"
    assert normalize_backbone("mobilenet") == "mobilenetv2"
    assert normalize_backbone("efficientnet_b0") == "efficientnet-b0"


def test_small_densenet_factory_preserves_feature_contract():
    encoder = build_feature_encoder(
        "densenet121",
        {
            "num_classes": 5,
            "num_init_features": 8,
            "growth_rate": 4,
            "block_config": (1, 1, 1, 1),
            "bn_size": 2,
        },
    )
    output = encoder(torch.randn(2, 1, 32, 32, 32))
    assert output.shape == (2, encoder.feature_dim)


def test_moco_metadata_records_backbone_and_encoder_config():
    model = MoCoV2(
        backbone="densenet121",
        encoder_kwargs={
            "num_classes": 5,
            "num_init_features": 8,
            "growth_rate": 4,
            "block_config": (1, 1, 1, 1),
            "bn_size": 2,
        },
        projection_dim=6,
        projector_hidden_dim=8,
        queue_size=8,
    )
    config = model.model_config()
    assert config["backbone"] == "densenet121"
    assert config["feature_dim"] == model.encoder_q.feature_dim
    assert config["encoder_kwargs"]["growth_rate"] == 4
