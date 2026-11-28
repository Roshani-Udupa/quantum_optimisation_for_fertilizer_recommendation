from dataclasses import asdict
from functools import lru_cache
from itertools import product

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import DiagonalGate
from qiskit.quantum_info import Statevector
from scipy.optimize import minimize
from sklearn.linear_model import Ridge
from sklearn.preprocessing import PolynomialFeatures

from quantum.circuit import Architecture


def all_architectures(low, high):
    return [Architecture(*p) for p in product(range(low, high + 1), range(1, 5),
            ("y", "yz", "xyz"), ("linear", "circular"), (False, True), (False, True))
            if p[0] != 3 or p[3] != "circular"]


def index(arch, low):
    return ((arch.k - low) | ((arch.layers - 1) << 3)
            | (("y", "yz", "xyz").index(arch.rotations) << 5)
            | ((arch.entanglement == "circular") << 7)
            | (arch.reupload << 8) | (arch.zz << 9))


@lru_cache
def resource_table(low, high):
    space = all_architectures(low, high)
    values = np.array([[a.resources[key] for key in ("depth", "cx_count", "quantum_parameters")]
                       for a in space])
    costs = np.mean(values / values.max(axis=0), axis=1)
    return dict(zip(space, costs))


def optimize_qaoa(observations, low, high, count, penalty=.15):
    costs = resource_table(low, high)
    archs = list(costs)
    bits = 10
    indices = np.array([index(a, low) for a in archs])
    features = PolynomialFeatures(2, interaction_only=True, include_bias=False).fit_transform(
        (indices[:, None] >> np.arange(bits)) & 1)
    positions = {a: i for i, a in enumerate(archs)}
    model = Ridge(alpha=2.).fit([features[positions[a]] for a, _ in observations],
                                 [score for _, score in observations])
    estimate = np.clip(model.predict(features), 0, 1)
    for arch, score in observations:
        estimate[positions[arch]] = score
    energy = 1 - estimate + penalty * np.array(list(costs.values()))
    energies = np.full(2 ** bits, energy.max() + max(.25, np.ptp(energy)))
    energies[indices] = energy
    scaled = (energies - energies.min()) / np.ptp(energies)
    levels = 2

    def state(angles):
        wave = np.full(len(scaled), 1 / np.sqrt(len(scaled)), dtype=complex)
        for gamma, beta in zip(angles[:levels], angles[levels:]):
            wave *= np.exp(-1j * gamma * scaled)
            c, s = np.cos(beta), -1j * np.sin(beta)
            for q in range(bits):
                block = wave.reshape(-1, 2, 2 ** q)
                low, high = block[:, 0].copy(), block[:, 1].copy()
                block[:, 0], block[:, 1] = c * low + s * high, s * low + c * high
        return wave

    rng = np.random.default_rng(42)
    def objective(angles):
        return float(np.dot(abs(state(angles)) ** 2, scaled))

    starts = np.vstack((np.zeros(levels * 2), rng.uniform(-np.pi, np.pi, (8, levels * 2))))
    best = min((minimize(objective, start, method="L-BFGS-B",
                         bounds=[(-np.pi, np.pi)] * (levels * 2), options={"maxiter": 60})
                for start in starts), key=lambda result: result.fun)
    circuit = QuantumCircuit(bits)
    circuit.h(range(bits))
    for gamma, beta in zip(best.x[:levels], best.x[levels:]):
        circuit.append(DiagonalGate(np.exp(-1j * gamma * scaled)), range(bits))
        circuit.rx(2 * beta, range(bits))
    actual = Statevector.from_instruction(circuit).probabilities()
    np.testing.assert_allclose(actual, abs(state(best.x)) ** 2, atol=1e-10, rtol=0)
    ranked = np.argsort(-actual[indices], kind="stable")[:count]
    shortlist = [archs[i] for i in ranked]
    report = dict(layers=levels, qubits=bits, penalty=penalty,
                  scaled_expected_energy=float(best.fun), scaled_uniform_energy=float(scaled.mean()),
                  valid_probability_mass=float(actual[indices].sum()), angles=best.x.tolist(),
                  candidates=[dict(architecture=asdict(archs[i]), probability=float(actual[indices[i]]),
                                   estimated_f1=float(estimate[i]), cost=float(costs[archs[i]]))
                              for i in ranked])
    return shortlist, report
