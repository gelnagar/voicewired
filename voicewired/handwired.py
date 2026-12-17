"""Hand-wired neural networks in Python, after https://chenglou.me/handwired/

The idea: ordinary branching code is rewritten as a fixed network of ReLU
units whose weights are *computed from the code*, not trained. The result is
exact on grid-aligned inputs, and differentiable.

Two primitives only (same as the original):
    affine(terms, bias)                    -> sum(coef * wire) + bias
    reglu(left, left_bias, gate, gate_bias) -> (left + lb) * max(0, gate + gb)
Everything else (compare, and/or/not, select) is built from those.

Copied from https://github.com/gelnagar/Handwired-Python-neural-network
(the Circuit class only, without the demos).
"""
import numpy as np

F = np.float32


class Wire(int):
    """Index of a value in the network (distinct from a plain int constant)."""


class Circuit:
    def __init__(self, inputs, grid=1.0):
        """inputs: list of names. grid: spacing every compared value sits on."""
        self.names = list(inputs)
        self.grid = grid
        self.ops = []                      # one per non-input wire
        self.depth = [0] * len(inputs)     # layer index of each wire
        self.n_weights = 0
        for i, name in enumerate(inputs):
            setattr(self, name, Wire(i))

    # ---- the two primitives -------------------------------------------
    def _add(self, op, deps, n_weights):
        self.ops.append(op)
        self.depth.append(1 + max((self.depth[w] for w in deps), default=0))
        self.n_weights += n_weights
        return Wire(len(self.depth) - 1)

    def affine(self, terms, bias=0.0):
        return self._add(("affine", terms, bias), [w for w, _ in terms], len(terms) + 1)

    def reglu(self, left, left_bias, gate, gate_bias):
        deps = [w for w, _ in left] + [w for w, _ in gate]
        return self._add(("reglu", left, left_bias, gate, gate_bias), deps, len(deps) + 2)

    # ---- built from the primitives ------------------------------------
    def _lin(self, x):
        """A Wire or a numeric constant as (terms, bias)."""
        return ([(x, 1.0)], 0.0) if isinstance(x, Wire) else ([], float(x))

    def _diff(self, a, b, shift=0.0):
        """(a - b) / grid + shift, as (terms, bias)."""
        (ta, ba), (tb, bb) = self._lin(a), self._lin(b)
        g = self.grid
        terms = [(w, c / g) for w, c in ta] + [(w, -c / g) for w, c in tb]
        return terms, (ba - bb) / g + shift

    def relu(self, terms, bias=0.0):
        return self.reglu([], 1.0, terms, bias)

    def gt(self, a, b):
        """1 if a > b else 0. Exact when a and b are multiples of grid."""
        t, k = self._diff(a, b)
        return self.affine([(self.relu(t, k), 1.0), (self.relu(t, k - 1), -1.0)])

    def ge(self, a, b):
        t, k = self._diff(a, b, shift=1.0)
        return self.affine([(self.relu(t, k), 1.0), (self.relu(t, k - 1), -1.0)])

    def lt(self, a, b):
        return self.gt(b, a)

    def le(self, a, b):
        return self.ge(b, a)

    def eq(self, a, b):
        """Triangle bump: relu(d+1) - 2 relu(d) + relu(d-1) is 1 only at d = 0."""
        t, k = self._diff(a, b)
        return self.affine([(self.relu(t, k + 1), 1.0), (self.relu(t, k), -2.0),
                            (self.relu(t, k - 1), 1.0)])

    def not_(self, bit):
        return self.affine([(bit, -1.0)], 1.0)

    def all(self, *bits):
        return self.relu([(b, 1.0) for b in bits], -(len(bits) - 1))

    def any(self, *bits):
        return self.not_(self.all(*[self.not_(b) for b in bits]))

    def select(self, cond, off, on):
        """cond ? on : off  ==  off + (on - off) * relu(cond). Branchless if."""
        (t_on, b_on), (t_off, b_off) = self._lin(on), self._lin(off)
        left = t_on + [(w, -c) for w, c in t_off]
        gated = self.reglu(left, b_on - b_off, [(cond, 1.0)], 0.0)
        return self.affine([(gated, 1.0)] + t_off, b_off)

    # ---- running it ---------------------------------------------------
    def _forward(self, inputs):
        vals = [np.asarray(inputs[n], dtype=F) for n in self.names]
        pre = []                                    # (left, gate) kept for backward
        dot = lambda terms, bias: sum((F(c) * vals[w] for w, c in terms), F(bias))
        for op in self.ops:
            if op[0] == "affine":
                vals.append(F(dot(op[1], op[2])))
                pre.append(None)
            else:
                left, gate = F(dot(op[1], op[2])), F(dot(op[3], op[4]))
                vals.append(F(left * np.maximum(F(0), gate)))
                pre.append((left, gate))
        return vals, pre

    def run(self, out, **inputs):
        """Evaluate wire(s) `out`. Inputs may be scalars or numpy arrays."""
        vals, _ = self._forward(inputs)
        return vals[out] if isinstance(out, Wire) else [vals[w] for w in out]

    def grad(self, out, **inputs):
        """d out / d each input, by reverse-mode through the same network."""
        vals, pre = self._forward(inputs)
        g = [np.zeros_like(vals[out]) for _ in vals]
        g[out] = np.ones_like(vals[out])
        n_in = len(self.names)
        for i in reversed(range(len(self.ops))):
            op, go = self.ops[i], g[n_in + i]
            if op[0] == "affine":
                for w, c in op[1]:
                    g[w] = g[w] + F(c) * go
            else:
                left, gate = pre[i]
                for w, c in op[1]:
                    g[w] = g[w] + F(c) * np.maximum(F(0), gate) * go
                for w, c in op[3]:
                    g[w] = g[w] + F(c) * left * (gate > 0) * go
        return {n: g[i] for i, n in enumerate(self.names)}

    def stats(self):
        return f"{len(self.ops)} units, {max(self.depth)} layers, {self.n_weights} weights, 0 training"
