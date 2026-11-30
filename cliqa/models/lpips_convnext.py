import os
from typing import Any, Self

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models.convnext import ConvNeXt_Base_Weights, ConvNeXt_Tiny_Weights, convnext_base, convnext_tiny
from torchvision.models.feature_extraction import create_feature_extractor

from nunif.models import Model, register_model
from nunif.modules.compile_wrapper import conditional_compile
from nunif.modules.norm import RMSNorm2d
from nunif.modules.pad import get_pad_size
from nunif.modules.reflection_pad2d import reflection_pad2d_naive

from .lpips_vgg import Dist2Logit


def convnext_create_feature_extractor(arch: str, return_nodes: dict[str, str]) -> nn.Module:
    if arch == "tiny":
        convnext = convnext_tiny(weights=ConvNeXt_Tiny_Weights.IMAGENET1K_V1).eval()
    elif arch == "base":
        convnext = convnext_base(weights=ConvNeXt_Base_Weights.IMAGENET1K_V1).eval()
    else:
        raise ValueError(f"Unsupported ConvNeXt arch: {arch}")
    return create_feature_extractor(convnext, return_nodes=return_nodes)


FEATURE_NODES: dict[str, str] = {
    "features.1": "l4",
    "features.3": "l8",
    "features.5": "l16",
    "features.7": "l32",
}
TINY_FEATURE_CHANNELS: dict[str, int] = {
    "l4": 96,
    "l8": 192,
    "l16": 384,
    "l32": 768,
}
BASE_FEATURE_CHANNELS: dict[str, int] = {
    "l4": 128,
    "l8": 256,
    "l16": 512,
    "l32": 1024,
}


class _LPIPSConvNeXt(Model):
    mean: torch.Tensor
    std: torch.Tensor

    def __init__(self, arch: str, feature_channels: dict[str, int]) -> None:
        super().__init__({})
        selected_layers = ["l4", "l8", "l16", "l32"]
        self.L = len(selected_layers)
        nodes = {}
        for layer_name, name in FEATURE_NODES.items():
            if name in selected_layers:
                nodes[layer_name] = name

        self.feature_extractor = convnext_create_feature_extractor(arch, nodes)
        self.feature_extractor.eval().requires_grad_(False)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False)

        self.rms_norm = nn.ModuleList([RMSNorm2d(feature_channels[selected_layers[i]]) for i in range(self.L)])

        # This module is called by the trainer
        self.dist2logit = Dist2Logit()

    def train(self, mode: bool = True) -> Self:
        super().train(mode)
        self.feature_extractor.train(False)
        self.feature_extractor.requires_grad_(False)
        return self

    def preprocess(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 4:
            return (x - self.mean) / self.std
        else:
            return (x - self.mean.view(3, 1, 1)) / self.std.view(3, 1, 1)

    @conditional_compile(["NUNIF_TRAIN"])
    def forward(self, input: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        feats0 = list(self.feature_extractor(self.preprocess(input)).values())
        feats1 = list(self.feature_extractor(self.preprocess(target)).values())

        with torch.autocast(device_type=input.device.type, enabled=False):
            val: torch.Tensor | int = 0
            for i in range(self.L):
                f0 = self.rms_norm[i](feats0[i].float())
                f1 = self.rms_norm[i](feats1[i].detach().float())
                diff = (f0 - f1) ** 2
                diff = F.dropout(diff, p=0.5, training=self.training)
                dist = diff.mean(dim=[1, 2, 3], keepdim=True)
                val = val + dist

            assert isinstance(val, torch.Tensor)
            return val

    def trainable_state_dict(self) -> dict[str, Any]:
        return self.rms_norm.state_dict()

    def load_trainable_state_dict(self, state_dict: dict[str, Any]) -> None:
        self.rms_norm.load_state_dict(state_dict)

    def sparsity(self) -> list[float]:
        # NOTE: actual weight = 1 + weight; weight == -1 is zero.
        result: list[float] = []
        for norm in self.rms_norm:
            assert isinstance(norm, RMSNorm2d)
            result.append(
                (torch.isclose(norm.weight, -torch.ones_like(norm.weight)).count_nonzero() / norm.weight.numel()).item()
            )
        return result


@register_model
class LPIPSConvNeXtTiny(_LPIPSConvNeXt):
    name = "cliqa.lpips_convnext_tiny"

    def __init__(self) -> None:
        super().__init__("tiny", TINY_FEATURE_CHANNELS)


@register_model
class LPIPSConvNeXtBase(_LPIPSConvNeXt):
    name = "cliqa.lpips_convnext_base"

    def __init__(self) -> None:
        super().__init__("base", BASE_FEATURE_CHANNELS)


class _LPIPSConvNeXtLoss(_LPIPSConvNeXt):
    ARCH: str
    FEATURE_CHANNELS: dict[str, int]
    L32_URL: str

    def __init__(self, reduction: str = "mean") -> None:
        super().__init__(self.ARCH, self.FEATURE_CHANNELS)
        assert reduction in {"mean", "sum", "none"}
        self.reduction = reduction
        self.eval()

    def train(self, mode: bool = True) -> Self:
        super().train(False)
        self.requires_grad_(False)
        return self

    @classmethod
    def from_pretrained(cls, reduction: str = "mean") -> Self:
        url = cls.L32_URL

        # loading the backbone checkpoint
        model = cls(reduction=reduction)

        # loading the trainable weights
        if os.path.exists(url):
            state_dict = torch.load(url, weights_only=True, map_location="cpu")
        else:
            state_dict = torch.hub.load_state_dict_from_url(url, weights_only=True, map_location="cpu")
        model.load_trainable_state_dict(state_dict)
        model.eval()

        return model

    def forward(self, input: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pad = get_pad_size(input, 32, random_shift=False)
        input = reflection_pad2d_naive(input, pad, detach=True)
        target = reflection_pad2d_naive(target, pad, detach=True)
        loss = super().forward(input, target).view(-1)
        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss


class LPIPSConvNeXtTinyLoss(_LPIPSConvNeXtLoss):
    ARCH = "tiny"
    FEATURE_CHANNELS = TINY_FEATURE_CHANNELS
    # TODO: upload after testing
    L32_URL = "models/lpips_convnext_tiny_epoch/lpips_convnext_tiny_l32.pth"


class LPIPSConvNeXtBaseLoss(_LPIPSConvNeXtLoss):
    ARCH = "base"
    FEATURE_CHANNELS = BASE_FEATURE_CHANNELS
    # TODO: upload after testing
    L32_URL = "models/lpips_convnext_base_epoch/lpips_convnext_base_l32.pth"


def _test() -> None:
    model = LPIPSConvNeXtTiny().cuda()
    x = torch.zeros((4, 3, 64, 64)).cuda()
    print(model(x, x).shape)


def _extract_state_dict() -> None:
    import argparse

    from nunif.models import load_model

    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--input", "-i", type=str, nargs="+", required=True, help="input checkpoints")
    parser.add_argument("--output", "-o", type=str, required=True, help="output checkpoint")
    args = parser.parse_args()

    state_dict: dict[str, Any] | None = None
    for checkpoint in args.input:
        model, _ = load_model(checkpoint)
        model = model.cpu()
        print(f"{checkpoint}: sparsity: {model.sparsity()}")
        if state_dict is None:
            state_dict = model.trainable_state_dict()
        else:
            for k, v in model.trainable_state_dict().items():
                state_dict[k] += v
    assert state_dict is not None
    for k, v in state_dict.items():
        state_dict[k] /= len(args.input)

    model.load_trainable_state_dict(state_dict)
    torch.save(state_dict, args.output)
    print("merged", args.output, "sparsity", model.sparsity())


if __name__ == "__main__":
    # _test()
    _extract_state_dict()
