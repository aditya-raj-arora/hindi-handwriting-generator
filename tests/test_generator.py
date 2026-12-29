import torch

from hhw.generator import LATENT, Generator, flow_loss, sample
from hhw.text_encoder import AksharaInput, TextEncoder


def test_akshara_tokens():
    ids = AksharaInput.prepare(["कमल", "क्षत्रिय", "र्म"])
    assert (ids > 0).any(2).sum(1).tolist() == [3, 3, 1]
    assert (ids[1, 0] > 0).sum() == 3  # क ् ष
    assert not torch.equal(ids[0], ids[1])


def test_order_and_padding():
    torch.manual_seed(0)
    enc = TextEncoder("akshara", 64).eval()
    keep = torch.zeros(1, dtype=torch.bool)
    a, mask = enc(AksharaInput.prepare(["कमल"]), keep)
    b, _ = enc(AksharaInput.prepare(["मकल"]), keep)
    assert mask.sum() == 3 and not torch.allclose(a[0, :3], b[0, :3])
    # Signs are placed inside the akshara: कि and िक are different tokens
    c, _ = enc.input(AksharaInput.prepare(["क्ष"]))
    d, _ = enc.input(AksharaInput.prepare(["ष्क"]))
    assert not torch.allclose(c[0, 0], d[0, 0])
    text, mask = enc(AksharaInput.prepare(["कमल"]), ~keep)
    assert mask.sum() == 1 and torch.equal(text[0, 0], enc.no_text)


def test_loss_and_sampling_run_and_padding_is_ignored():
    torch.manual_seed(0)
    net = Generator("akshara", channels=(32, 64), c_text=64)
    torch.nn.init.normal_(net.conv_out.weight, std=0.1)
    words, writer = AksharaInput.prepare(["कमल", "हिंदी"]), torch.tensor([1, 12])
    flow_loss(net, torch.randn(2, *LATENT), words, writer).backward()
    assert all(p.grad is not None for p in net.parameters())
    x, t = torch.randn(1, *LATENT), torch.tensor([0.5])
    text, mask = net.text(words[:1], torch.tensor([False]))
    a = net(x, t, text, mask, writer[:1])
    b = net(x, t, torch.where(mask[..., None], text, 99.0), mask, writer[:1])
    assert torch.allclose(a, b, atol=1e-5)
