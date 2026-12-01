"""Circuit and simulator tests (CLAUDE.md Section 8): edge lists, parameter parity,
additivity, simulator agreement with Qiskit, little-endian mapping, gradients, determinism."""
import numpy as np
import pytest

pytest.importorskip("qiskit")
torch = pytest.importorskip("torch")

from qnlp_c1.circuits import (TOPOLOGIES, build_circuit, cnot_sequence, edge_list,  # noqa: E402
                              statevector, z_expectations)
from qnlp_c1.simulator import TorchVQC  # noqa: E402
from qnlp_c1.utils import set_global_seed  # noqa: E402

LAYERS = 2


# --------------------------------------------------------------------------- structure

def test_edge_counts_n8():
    counts = {t: len(edge_list(t, 8)) for t in TOPOLOGIES}
    assert counts == {"none": 0, "linear": 7, "circular": 8, "full": 28}


def test_edge_order_n8():
    assert edge_list("linear", 8) == [(i, i + 1) for i in range(7)]
    assert edge_list("circular", 8) == [(i, i + 1) for i in range(7)] + [(7, 0)]
    full = edge_list("full", 8)
    assert full == sorted(full) and full[0] == (0, 1) and full[-1] == (6, 7)


@pytest.mark.parametrize("topology", TOPOLOGIES)
def test_qiskit_circuit_cnots_follow_edge_list(topology):
    qc, _, _ = build_circuit(8, LAYERS, topology)
    assert cnot_sequence(qc) == edge_list(topology, 8) * LAYERS


def test_parameter_parity():
    n = 8
    qiskit_counts = {t: build_circuit(n, LAYERS, t)[0].num_parameters for t in TOPOLOGIES}
    assert set(qiskit_counts.values()) == {n + 2 * n * LAYERS}  # inputs + quantum weights
    torch_counts = {t: sum(p.numel() for p in TorchVQC(n, LAYERS, t).parameters()) for t in TOPOLOGIES}
    assert set(torch_counts.values()) == {2 * n * LAYERS + n + 1}  # quantum + Linear(n, 1)


# --------------------------------------------------------------------------- helpers

def _random_inputs(n, rng):
    x = rng.uniform(0, np.pi, size=n)
    w = rng.uniform(0, 2 * np.pi, size=2 * n * LAYERS)
    return x, w


def _torch_model_with_weights(n, topology, w):
    model = TorchVQC(n, LAYERS, topology)
    w = torch.tensor(w, dtype=torch.float64).reshape(LAYERS, 2, n)
    with torch.no_grad():
        model.theta.copy_(w[:, 0])
        model.phi.copy_(w[:, 1])
    return model


# --------------------------------------------------------------------------- agreement with Qiskit

@pytest.mark.parametrize("n", [4, 5])
@pytest.mark.parametrize("topology", TOPOLOGIES)
def test_torch_simulator_matches_qiskit(n, topology):
    rng = np.random.default_rng(1234 + n)
    qc, xp, wp = build_circuit(n, LAYERS, topology)
    for _ in range(3):
        x, w = _random_inputs(n, rng)
        model = _torch_model_with_weights(n, topology, w)
        np.testing.assert_allclose(model.flat_weights().detach().numpy(), w)  # same weight order
        xt = torch.tensor(x).unsqueeze(0)
        with torch.no_grad():
            state_t = model.statevector(xt)[0].numpy()
            z_t = model.expectations(xt)[0].numpy()
        np.testing.assert_allclose(state_t, statevector(qc, xp, wp, x, w), atol=1e-6)
        np.testing.assert_allclose(z_t, z_expectations(qc, xp, wp, x, w), atol=1e-6)


@pytest.mark.parametrize("n", [4, 6])
def test_little_endian_feature_mapping(n):
    """RY(pi) flips qubit j to |1>, so only <Z_j> becomes -1, and the basis index is 2**j."""
    for j in range(n):
        x = np.zeros(n)
        x[j] = np.pi
        w = np.zeros(2 * n * LAYERS)
        expected = np.ones(n)
        expected[j] = -1.0
        qc, xp, wp = build_circuit(n, LAYERS, "none")
        np.testing.assert_allclose(z_expectations(qc, xp, wp, x, w), expected, atol=1e-9)
        assert np.argmax(np.abs(statevector(qc, xp, wp, x, w))) == 2 ** j
        model = _torch_model_with_weights(n, "none", w)
        with torch.no_grad():
            z_t = model.expectations(torch.tensor(x).unsqueeze(0))[0].numpy()
        np.testing.assert_allclose(z_t, expected, atol=1e-9)


# --------------------------------------------------------------------------- additivity of `none`

def test_none_topology_is_additive():
    """Without CNOTs the state is a product state: <Z_i> depends on x_i only."""
    n = 5
    rng = np.random.default_rng(7)
    x, w = _random_inputs(n, rng)
    qc, xp, wp = build_circuit(n, LAYERS, "none")
    model = _torch_model_with_weights(n, "none", w)
    base_q = z_expectations(qc, xp, wp, x, w)
    with torch.no_grad():
        base_t = model.expectations(torch.tensor(x).unsqueeze(0))[0].numpy()
    for j in range(n):
        x2 = x.copy()
        x2[j] += 0.7
        z_q = z_expectations(qc, xp, wp, x2, w)
        with torch.no_grad():
            z_t = model.expectations(torch.tensor(x2).unsqueeze(0))[0].numpy()
        others = [i for i in range(n) if i != j]
        np.testing.assert_allclose(z_q[others], base_q[others], atol=1e-8)
        np.testing.assert_allclose(z_t[others], base_t[others], atol=1e-8)
        assert abs(z_q[j] - base_q[j]) > 1e-6  # the perturbed feature does matter


def test_entangling_topology_is_not_additive():
    """Sanity check of the test above: with CNOTs, changing x_0 moves other qubits too."""
    n = 5
    rng = np.random.default_rng(8)
    x, w = _random_inputs(n, rng)
    qc, xp, wp = build_circuit(n, LAYERS, "linear")
    x2 = x.copy()
    x2[0] += 0.7
    diff = np.abs(z_expectations(qc, xp, wp, x2, w) - z_expectations(qc, xp, wp, x, w))
    assert diff[1:].max() > 1e-6


# --------------------------------------------------------------------------- gradients

@pytest.mark.parametrize("topology", TOPOLOGIES)
def test_torch_gradient_matches_parameter_shift(topology):
    """For RY/RZ, d<Z>/dw = (f(w + pi/2) - f(w - pi/2)) / 2 exactly (parameter-shift rule)."""
    n = 4
    rng = np.random.default_rng(99)
    x, w = _random_inputs(n, rng)
    coeffs = rng.normal(size=n)
    qc, xp, wp = build_circuit(n, LAYERS, topology)

    def f(weights):
        return float(coeffs @ z_expectations(qc, xp, wp, x, weights))

    shift_grad = np.zeros_like(w)
    for k in range(len(w)):
        plus, minus = w.copy(), w.copy()
        plus[k] += np.pi / 2
        minus[k] -= np.pi / 2
        shift_grad[k] = (f(plus) - f(minus)) / 2

    model = _torch_model_with_weights(n, topology, w)
    value = model.expectations(torch.tensor(x).unsqueeze(0))[0] @ torch.tensor(coeffs)
    value.backward()
    torch_grad = torch.stack([model.theta.grad, model.phi.grad], dim=1).reshape(-1).numpy()
    np.testing.assert_allclose(torch_grad, shift_grad, atol=1e-6)


def test_gradients_finite_at_zero_input():
    model = TorchVQC(4, LAYERS, "full")
    loss = model(torch.zeros(3, 4)).sum()
    loss.backward()
    for p in model.parameters():
        assert torch.isfinite(p.grad).all()


# --------------------------------------------------------------------------- determinism

def test_same_seed_same_model_and_output():
    x = torch.rand(6, 5) * np.pi
    outs = []
    for _ in range(2):
        set_global_seed(3)
        model = TorchVQC(5, LAYERS, "circular")
        outs.append(model(x).detach())
    assert torch.equal(outs[0], outs[1])


def test_bad_input_shape_rejected():
    with pytest.raises(ValueError):
        TorchVQC(4, LAYERS, "none")(torch.zeros(2, 5))
