"""Fast checks of the library on random data; no downloads, runs on a CPU. Run with ``pytest``."""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from signcode import channel_removal, data, geometry, knn  # noqa: E402
from signcode.activations import ACTIVATIONS, sign  # noqa: E402
from signcode.codes import all_layer_code, last_layer_code  # noqa: E402
from signcode.interventions import flip_signs, replace_magnitudes  # noqa: E402
from signcode.models import FFNN, ConvNet, ResNet, ViT, resnet_layout, scaled_resnet  # noqa: E402
from signcode.repulsion import q_statistic, repulsion_loss, repulsion_weight  # noqa: E402

torch.manual_seed(0)
IMAGES = torch.randn(6, 3, 32, 32)
MODELS = dict(ffnn=lambda a: FFNN(32, 3, a), convnet=lambda a: ConvNet(a), resnet=lambda a: scaled_resnet(4, 5, a),
              vit=lambda a: ViT(16, 2, 4, a))


@pytest.fixture(params=[(m, a) for m in MODELS for a in ACTIVATIONS], ids=lambda p: "-".join(p))
def model(request):
    name, activation = request.param
    return MODELS[name](activation).eval()


def generator():
    return torch.Generator().manual_seed(0)


def test_sign_of_zero_is_minus_one():
    assert sign(torch.tensor([-2.0, 0.0, 3.0])).tolist() == [-1, -1, 1]


def test_activations_preserve_signs():
    z = torch.linspace(-4, 4, 81)
    for phi in ACTIVATIONS.values():
        assert torch.equal(phi(z) > 0, z > 0)


def test_sites_and_code_length(model):
    code, logits = last_layer_code(model, IMAGES)
    assert logits.shape == (6, 10) and set(code.unique().tolist()) <= {-1, 1}
    seen = []
    model(IMAGES, tap=lambda name, z: seen.append(name))
    assert [s for s in seen if s in model.sites] == model.sites
    assert len(all_layer_code(model, IMAGES)) == 6


def test_code_sizes_of_the_paper():
    assert last_layer_code(ResNet(), IMAGES)[0].shape[1] == 2 * 512 * 4                 # pooled branch and output code
    assert last_layer_code(ResNet(), IMAGES, pooled=False)[0].shape[1] == 512 * 4 * 4
    assert last_layer_code(ViT(192, 6, 3), IMAGES)[0].shape[1] == 384                   # [CLS] and first patch token


def test_parameter_counts_of_the_paper():
    count = lambda m: sum(p.numel() for p in m.parameters())                            # noqa: E731
    assert count(FFNN(1024, 8)) == 10_504_202
    assert count(scaled_resnet(16, 8)) == 701_466
    assert count(ViT(256, 6, 8)) == 4_771_082


def test_resnet_layout():
    assert [resnet_layout(d) for d in (5, 6, 10)] == [(2, 1, 1, 1), (2, 2, 1, 1), (3, 3, 2, 2)]


def test_interventions_do_nothing_at_alpha_zero(model):
    clean = model(IMAGES)
    assert torch.allclose(flip_signs(model, IMAGES, 0.0, generator()), clean, atol=1e-5)
    assert torch.allclose(replace_magnitudes(model, IMAGES, 0.0, generator()), clean, atol=1e-4)


def test_replacing_magnitudes_keeps_the_code():
    net, seen = FFNN(64, 3, "silu").eval(), {}
    net(IMAGES, tap=lambda n, z: seen.setdefault(n, sign(z)))
    produced = {}
    original = net.output_layer.forward
    net.output_layer.forward = lambda h: produced.setdefault("h", h) is None or original(h)
    replace_magnitudes(net, IMAGES, 1.0, generator())
    assert torch.equal(sign(produced["h"]), seen["layer3"])


def test_flipping_every_sign_of_a_tanh_network_without_bias_is_a_symmetry():
    net = FFNN(32, 2, "tanh").eval()                                                    # biases start at zero
    assert torch.allclose(flip_signs(net, IMAGES, 1.0, generator()), net(IMAGES), atol=1e-5)


def test_nearest_matches_hamming_distance():
    bank, query = sign(torch.randn(200, 33)), sign(torch.randn(20, 33))
    hamming = (query[:, None] != bank[None]).sum(2)
    index = knn.nearest(query, bank, 7)
    expected = (hamming * 1000 + torch.arange(200)).topk(7, dim=1, largest=False).indices
    assert torch.equal(index, expected)


def test_sign_knn_reads_its_own_bank():
    code, y = sign(torch.randn(100, 64)), torch.randint(0, 10, (100,))
    assert knn.accuracy(code, y, code, y, k=1) == 1.0
    assert knn.accuracy(code[:50], y[:50], code, y, k=1) == 1.0


def test_soft_posterior_is_normalised_and_sharp_for_large_beta():
    bank, y = sign(torch.randn(300, 64)), torch.randint(0, 3, (300,))
    ll = torch.stack([knn.posterior_log_likelihood(bank[:20], torch.full((20,), c), bank, y, num_classes=3) for c in range(3)])
    assert torch.allclose(ll.exp().sum(0), torch.ones(20, len(knn.BETAS)), atol=1e-4)
    assert (ll[y[:20], torch.arange(20), -1] > -1e-3).all()


def test_vote_stability_bounds_the_error():
    z, y = torch.randn(500, 40), torch.randint(0, 5, (500,))
    q, yq = torch.randn(100, 40), torch.randint(0, 5, (100,))
    angular = (torch.nn.functional.normalize(q) @ torch.nn.functional.normalize(z).T).topk(15).indices
    s = knn.vote_stability(knn.nearest(sign(q), sign(z)), angular, y, yq, 5)
    assert (s["label_swaps"] <= s["exchanged"]).all()
    for swaps in (s["exchanged"], s["label_swaps"]):
        stable = s["margin"] > 2 * swaps
        assert (s["code_correct"] == s["angular_correct"])[stable].all()


def test_repulsion_loss_matches_its_definition():
    z, y = [torch.randn(12, 8), torch.randn(12, 5)], torch.randint(0, 3, (12,))
    g = torch.nn.functional.normalize(torch.sigmoid(torch.cat(z, 1) / 0.5), dim=1)
    pairs = [(i, j) for i in range(12) for j in range(12) if i != j and y[i] == y[j]]
    expected = sum(float(g[i] @ g[j]) ** 2 for i, j in pairs) / len(pairs)
    assert float(repulsion_loss(z, y, tau=0.5)) == pytest.approx(expected, rel=1e-4)
    assert [repulsion_weight(e) for e in (0, 5, 105, 205, 900)] == [0, 0, 250, 500, 500]


def test_q_is_the_vote_on_shifted_training_images():
    x, y = torch.rand(60, 3, 32, 32), torch.arange(60) % 2
    q, detail = q_statistic(FFNN(64, 2), x, y, lambda v: v, n_queries=20, spacing=1.0)
    assert q == detail["shift_votes"][0] and 0 <= q <= 1


def test_class_contrast_and_margin_see_separated_classes():
    y = torch.arange(200) % 2
    centre = sign(torch.randn(2, 64))[y]
    noisy = torch.where(torch.rand(200, 64) < 0.1, -centre, centre)
    chance = sign(torch.randn(200, 64))
    assert geometry.class_contrast(noisy, y, 2) > 0.5 > 0.1 > geometry.class_contrast(chance, y, 2)
    assert geometry.class_margin(noisy[:50], y[:50], noisy[50:], y[50:]) > 0.3


def test_random_hyperplanes_match_the_activity_of_the_layer():
    z = torch.randn(2000, 64) - 1
    bank, query = geometry.random_hyperplane_codes(z, z[:10], 128, seed=0)
    assert float((bank > 0).float().mean()) == pytest.approx(float((z > 0).float().mean()), abs=0.03)
    assert torch.equal(bank[:10], query)


def test_neural_collapse_of_collapsed_features():
    y = torch.arange(100) % 10
    features = torch.eye(10)[y] + 1e-3 * torch.randn(100, 10)
    nc = geometry.neural_collapse(features, y, torch.eye(10) - 0.1, features, y)
    assert nc["nc1"] < 1e-3 and nc["nc2"] < 1e-3 and nc["nc3"] > 0.99 and nc["nc4"] == 1


def test_sign_purity():
    code = torch.tensor([[1, 1], [1, 1], [1, 0], [0, 0], [0, 0]])
    assert geometry.sign_purity(code, torch.tensor([0, 1, 1, 2, 2])) == pytest.approx(0.6)


def test_rotation_keeps_angles():
    q = geometry.haar_rotation(16, 0)
    assert torch.allclose(q @ q.T, torch.eye(16), atol=1e-5)
    z = torch.randn(4, 16, 3, 3)
    assert torch.allclose(geometry.rotated_activation(lambda v: v, q)(z), z, atol=1e-5)


def test_asymmetry_of_relu_and_tanh():
    z = torch.randn(20000, 4)
    assert torch.allclose(geometry.activation_asymmetry(z, ACTIVATIONS["relu"])[2], torch.ones(4))
    assert geometry.activation_asymmetry(z, ACTIVATIONS["tanh"])[2].abs().max() < 0.05


@pytest.mark.parametrize("channel", ["sign", "magnitude1", "magnitude4"])
@pytest.mark.parametrize("name", list(MODELS))
def test_channel_removal_runs_and_leaves_untouched_units_alone(name, channel):
    net, bank = MODELS[name]("silu").eval(), torch.randn(40, 3, 32, 32)
    removal = channel_removal.fit(net, bank, channel)
    for layer in removal.values():
        layer.draw(0.0, generator())
    assert torch.equal(channel_removal.predictions(net, IMAGES, removal), net(IMAGES).argmax(1))
    for layer in removal.values():
        layer.draw(0.5, generator())
    assert channel_removal.predictions(net, IMAGES, removal).shape == (6,)


def test_augmentation_only_moves_pixels():
    x = torch.rand(8, 3, 32, 32) + 1
    out = data.augment(x, generator(), fill=torch.tensor([5.0, 6.0, 7.0]))
    padding = out == torch.tensor([5.0, 6.0, 7.0]).view(1, 3, 1, 1)
    assert out.shape == x.shape and all(set(o[~p].tolist()) <= set(i.flatten().tolist()) for o, p, i in zip(out, padding, x))
