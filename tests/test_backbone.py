import numpy as np
import pytest
import torch

from eeg01 import backbone
from eeg01.config import load_config
from eeg01.train import build_net, is_signal, load_inputs, prep_fn, to_input


def test_names_route_to_unchanged_image_cache():
    assert not is_signal("effb0_stft") and prep_fn("effb0_nvg") is to_input
    cfg = load_config()
    for m in backbone.METHODS:
        a, b = load_inputs(cfg, f"effb0_{m}", ["Z001", "S100"]), load_inputs(cfg, m, ["Z001", "S100"])
        assert a.dtype == torch.uint8 and a.shape == (2, 3, 224, 224) and torch.equal(a, b)


def test_signal_input_is_refused():
    with pytest.raises(AssertionError):
        backbone.cache_method("effb0_resnet1d")
    with pytest.raises(AssertionError):
        build_net("effb0_resnet1d", 3, 0.25, pretrained=False)


def test_network_and_head():
    torch.manual_seed(0)
    net = build_net("effb0_connectogram", 3, 0.25, pretrained=False)
    assert type(net).__name__ == "EfficientNet"
    head = net.classifier
    assert isinstance(head[0], torch.nn.Dropout) and head[0].p == 0.25 and head[1].in_features == 1280
    assert head[1].out_features == 3
    assert 4.0e6 < sum(p.numel() for p in net.parameters()) < 4.1e6
    assert type(build_net("connectogram", 3, 0.25, pretrained=False)).__name__ == "ResNet"   # unchanged


def test_forward_backward_deterministic_mode():
    torch.use_deterministic_algorithms(True)
    try:
        torch.manual_seed(0)
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        net = build_net("effb0_rp", 2, 0.25, pretrained=False).to(dev).train()
        x = to_input(torch.randint(0, 256, (4, 3, 224, 224), dtype=torch.uint8, device=dev))
        with torch.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
            out = net(x)
        loss = torch.nn.functional.cross_entropy(out.float(), torch.tensor([0, 1, 0, 1], device=dev))
        loss.backward()
        assert out.shape == (4, 2) and np.isfinite(loss.item())
    finally:
        torch.use_deterministic_algorithms(False)
