from dataclasses import dataclass
from functools import cached_property

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit import ParameterVector
from qiskit.quantum_info import Statevector
from scipy.special import softmax
from sklearn.metrics import f1_score


@dataclass(frozen=True)
class Architecture:
    k: int
    layers: int
    rotations: str
    entanglement: str
    reupload: bool
    zz: bool

    @cached_property
    def gates(self):
        gates = [("y", q, q, None) for q in range(self.k)]
        index = 0
        edges = [(q, q + 1) for q in range(self.k - 1)]
        if self.entanglement == "circular":
            edges.append((self.k - 1, 0))
        for _ in range(self.layers):
            if self.reupload:
                for q in range(self.k):
                    gates.append(("y", q, q, index))
                    index += 1
            for q in range(self.k):
                for axis in self.rotations:
                    gates.append((axis, q, None, index))
                    index += 1
            gates.extend(("cx", q, r, None) for q, r in edges)
        return gates

    @property
    def parameters(self):
        return self.k * self.layers * (len(self.rotations) + self.reupload)

    @cached_property
    def signs(self):
        indices = np.arange(2 ** self.k)
        z = (1 - 2 * ((indices[:, None] >> np.arange(self.k)) & 1)).astype(np.float32)
        return np.column_stack((z, z[:, :-1] * z[:, 1:])) if self.zz else z

    @cached_property
    def permutations(self):
        indices = np.arange(2 ** self.k)
        return {(q, r): indices ^ (((indices >> q) & 1) << r)
                for axis, q, r, _ in self.gates if axis == "cx"}

    def circuit(self, x, weights):
        circuit = QuantumCircuit(self.k)
        for axis, q, feature, parameter in self.gates:
            if axis == "cx":
                circuit.cx(q, feature)
            else:
                value = weights[parameter] if parameter is not None else 1
                if feature is not None:
                    value *= x[feature]
                getattr(circuit, "r" + axis)(value, q)
        return circuit

    @cached_property
    def resources(self):
        x = ParameterVector("x", self.k)
        p = ParameterVector("p", self.parameters)
        circuit = transpile(self.circuit(x, p), basis_gates=["rx", "ry", "rz", "cx"],
                            optimization_level=1, seed_transpiler=42)
        return dict(qubits=self.k, depth=circuit.depth(), gate_count=circuit.size(),
                    cx_count=circuit.count_ops().get("cx", 0), quantum_parameters=self.parameters)

    def simulate(self, x, weights, keep=False):
        x = x[:, :self.k]
        dtype = np.float32 if self.rotations == "y" else np.complex64
        state = np.zeros((len(x), 2 ** self.k), dtype=dtype)
        state[:, 0] = 1
        tape = []
        for axis, q, feature, parameter in self.gates:
            if axis == "cx":
                state = np.take(state, self.permutations[q, feature], axis=1)
            else:
                angle = weights[parameter] if parameter is not None else 1
                if feature is not None:
                    angle *= x[:, feature, None, None]
                c, s = np.cos(angle / 2), np.sin(angle / 2)
                state = rotation(state, axis, q, c, s)
            if keep:
                tape.append(state)
        probabilities = state.real ** 2
        if dtype == np.complex64:
            probabilities += state.imag ** 2
        readout = probabilities @ self.signs
        return (readout, tape) if keep else readout

    def gradient(self, x, weights, tape, readout_gradient):
        adjoint = (readout_gradient @ self.signs.T) * tape[-1]
        gradient = np.zeros_like(weights)
        for (axis, q, feature, parameter), state in zip(reversed(self.gates), reversed(tape)):
            if axis == "cx":
                adjoint = np.take(adjoint, self.permutations[q, feature], axis=1)
                continue
            if parameter is None:
                break
            derivative = rotation(state, axis, q, 0, 1)
            product = (adjoint.conj() * derivative).real
            if feature is not None:
                product *= x[:, feature, None]
            gradient[parameter] = product.sum()
            angle = weights[parameter]
            if feature is not None:
                angle *= x[:, feature, None, None]
            adjoint = rotation(adjoint, axis, q, np.cos(angle / 2), -np.sin(angle / 2))
        return gradient


def rotation(state, axis, q, c, s):
    source = state.reshape(len(state), -1, 2, 2 ** q)
    result = np.empty_like(source)
    low, high = source[:, :, 0], source[:, :, 1]
    if axis == "y":
        result[:, :, 0] = c * low - s * high
        result[:, :, 1] = s * low + c * high
    elif axis == "x":
        result[:, :, 0] = c * low - 1j * s * high
        result[:, :, 1] = c * high - 1j * s * low
    else:
        result[:, :, 0] = (c - 1j * s) * low
        result[:, :, 1] = (c + 1j * s) * high
    return result.reshape(state.shape)


def verify(architecture, seed=42):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, np.pi, (20, architecture.k)).astype(np.float32)
    w = rng.normal(0, .1, architecture.parameters).astype(np.float32)
    actual = architecture.simulate(x, w)
    expected = np.array([abs(Statevector.from_instruction(architecture.circuit(row, w)).data) ** 2
                         @ architecture.signs for row in x])
    error = float(np.max(np.abs(expected - actual)))
    np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=0)
    readout, tape = architecture.simulate(x, w, keep=True)
    slope = rng.normal(size=readout.shape).astype(np.float32) / len(x)
    analytic = architecture.gradient(x, w, tape, slope)
    approximate = []
    for j in range(len(w)):
        delta = np.zeros_like(w)
        delta[j] = .003
        diff = architecture.simulate(x, w + delta) - architecture.simulate(x, w - delta)
        approximate.append(np.sum(diff * slope) / .006)
    np.testing.assert_allclose(analytic, approximate, atol=1e-4, rtol=.01)
    return error


class VQC:
    def __init__(self, architecture, classes, seed):
        self.arch = architecture
        self.classes = classes
        self.rng = np.random.default_rng(seed)
        dim = architecture.signs.shape[1]
        weights = self.rng.normal(0, .1, architecture.parameters).astype(np.float32)
        if architecture.reupload:
            weights.reshape(architecture.layers, -1)[:, :architecture.k] += 1
        self.parameters = [weights,
                           self.rng.normal(0, .1, (dim, classes)).astype(np.float32),
                           np.zeros(classes, dtype=np.float32)]

    def gradients(self, x, y, class_weight):
        w, head, bias = self.parameters
        readout, tape = self.arch.simulate(x, w, keep=True)
        d = softmax(readout @ head + bias, axis=1)
        d[np.arange(len(y)), y] -= 1
        scale = class_weight[y]
        d *= (scale / scale.sum())[:, None]
        return [self.arch.gradient(x, w, tape, d @ head.T), readout.T @ d, d.sum(axis=0)]

    def predict_proba(self, x):
        w, head, bias = self.parameters
        return np.concatenate([
            softmax(self.arch.simulate(x[i:i + 256], w) @ head + bias, axis=1)
            for i in range(0, len(x), 256)
        ])

    def fit(self, x, y, lr, batch, epochs, validation=None, patience=8, monitor=None, weight_power=1.):
        frequencies = np.bincount(y, minlength=self.classes)
        weights = ((len(y) / (self.classes * frequencies)) ** weight_power).astype(np.float32)
        first = [np.zeros_like(p) for p in self.parameters]
        second = [np.zeros_like(p) for p in self.parameters]
        best, best_epoch, best_values = -1., epochs, None
        step = 0
        for epoch in range(1, epochs + 1):
            order = self.rng.permutation(len(x))
            for start in range(0, len(x), batch):
                rows = order[start:start + batch]
                gradient = self.gradients(x[rows], y[rows], weights)
                step += 1
                for p, g, m, v in zip(self.parameters, gradient, first, second):
                    m *= .9
                    m += .1 * g
                    v *= .999
                    v += .001 * g ** 2
                    p -= (lr / (1 - .9 ** step)) * m / (np.sqrt(v / (1 - .999 ** step)) + 1e-8)
            if validation is not None:
                val_x, val_y = validation
                score = f1_score(val_y, self.predict_proba(val_x).argmax(axis=1),
                                 average="macro", zero_division=0)
                if monitor is not None:
                    monitor(epoch, score)
                if score > best:
                    best, best_epoch = score, epoch
                    best_values = [p.copy() for p in self.parameters]
                if epoch - best_epoch >= patience:
                    break
        if best_values is not None:
            self.parameters = best_values
        return best_epoch
