
import torch
import torch.nn as nn


def build_x3d_model(num_classes=2, pretrained=True):
    """
    Load X3D-S pretrained on Kinetics-400
    and replace its classification head.
    """

    model = torch.hub.load(
        "facebookresearch/pytorchvideo",
        "x3d_s",
        pretrained=pretrained
    )

    # Replace the original classification head
    head = model.blocks[5]

    head.proj = nn.Linear(
        in_features=head.proj.in_features,
        out_features=num_classes
    )

    # Remove original Softmax.
    # CrossEntropyLoss expects raw logits.
    head.activation = None

    return model


def freeze_backbone(model):
    """Train only the classification head."""

    for param in model.parameters():
        param.requires_grad = False

    for param in model.blocks[5].parameters():
        param.requires_grad = True


def unfreeze_last_blocks(model):
    """
    Fine-tune the last X3D blocks
    while keeping early feature extraction frozen.
    """

    for param in model.parameters():
        param.requires_grad = False

    # Unfreeze the last feature blocks and classification head
    for block_index in [3, 4, 5]:
        for param in model.blocks[block_index].parameters():
            param.requires_grad = True

    # Freeze BatchNorm parameters and running statistics
    for module in model.modules():
        if isinstance(
            module,
            (nn.BatchNorm3d, nn.BatchNorm2d)
        ):
            module.eval()

            for param in module.parameters():
                param.requires_grad = False


def keep_batchnorm_frozen(model):
    """Call after model.train() to preserve BN evaluation mode."""

    for module in model.modules():
        if isinstance(
            module,
            (nn.BatchNorm3d, nn.BatchNorm2d)
        ):
            module.eval()
