"""Turns the branches of grammar_source.py into neural network weights. No training.

`compile_machine` reads the source of `tick` (and everything it calls) and follows
it with symbols instead of numbers. Every value becomes a weighted sum of ReLU
units, in the spirit of https://chenglou.me/handwired/ :

    x == y         relu(d+1) - 2 relu(d) + relu(d-1),  d = x - y
    x < y          relu(d) - relu(d-1),                d = y - x
    a and b        relu(a + b - 1)
    v if c else 0  relu(v - max(v) * (1 - c))
    TABLE[x]       sum of TABLE[k] * (x == k)

`MachineNet` then runs the result as a stack of plain linear layers with a ReLU
after each (weights that are 0 are left out, which changes nothing), feeding the state it computes back in at the next tick.

Every number in the network is a whole number. The compiler works out the largest
sum any unit can form and refuses to build a network in which one could pass 2**24,
beyond which 32-bit floats stop being exact. So the network does not approximate
the source; it computes the same thing.
"""
import ast
import inspect
from functools import cached_property, reduce

import numpy as np
import torch

from . import grammar_source as G

EXACT = 2 ** 24                    # whole numbers up to here are exact in float32


class Sum:
    """A weighted sum of units plus a constant, with the range its value can take."""

    __slots__ = ("terms", "bias", "lo", "hi")

    def __init__(self, terms, bias, lo, hi):
        self.terms, self.bias, self.lo, self.hi = terms, bias, lo, hi

    @property
    def constant(self):
        return not self.terms

    def key(self):
        return tuple(sorted(self.terms.items())), self.bias


def const(n):
    return Sum({}, int(n), int(n), int(n))


def total(parts, lo=None, hi=None):
    """Sum of (weight, Sum) pairs. lo and hi tighten the range where more is known."""
    terms, bias, low, high = {}, 0, 0, 0
    for w, x in parts:
        bias += w * x.bias
        low += w * (x.lo if w > 0 else x.hi)
        high += w * (x.hi if w > 0 else x.lo)
        for unit, c in x.terms.items():
            terms[unit] = terms.get(unit, 0) + w * c
    terms = {u: c for u, c in terms.items() if c}
    if not terms:
        return const(bias)
    return Sum(terms, bias, low if lo is None else max(lo, low), high if hi is None else min(hi, high))


class Network:
    """ReLU units, each reading a weighted sum of earlier ones. Equal units are shared."""

    def __init__(self, limits):
        self.limits = list(limits)              # largest value of each unit; inputs come first
        self.inputs = len(self.limits)
        self.layer = [0] * self.inputs
        self.sums = []                          # what each non-input unit reads
        self.known = {}

    def input(self, i):
        return Sum({i: 1}, 0, 0, self.limits[i]) if self.limits[i] else const(0)

    def check_exact(self, x):
        assert sum(abs(c) * self.limits[u] for u, c in x.terms.items()) + abs(x.bias) < EXACT, "sum too large"

    def relu(self, x):
        if x.lo >= 0:
            return x
        if x.hi <= 0:
            return const(0)
        return self.unit(x)

    def unit(self, x):
        """A unit of its own for a sum. For a sum that is never negative it is just a copy,
        which keeps later sums short."""
        if x.constant or (len(x.terms) == 1 and x.bias == 0 and list(x.terms.values()) == [1]):
            return x
        key = x.key()
        if key not in self.known:
            self.check_exact(x)
            self.known[key] = len(self.limits)
            self.limits.append(x.hi)
            self.layer.append(1 + max(self.layer[u] for u in x.terms))
            self.sums.append(x)
        unit = self.known[key]
        return Sum({unit: 1}, 0, 0, self.limits[unit])

    # ---- yes/no values are 0 or 1 ------------------------------------------
    def less(self, a, b):
        d = total([(1, b), (-1, a)])
        return total([(1, self.relu(d)), (-1, self.relu(total([(1, d), (-1, const(1))])))], 0, 1)

    def equal(self, a, b):
        d = total([(1, a), (-1, b)])
        if d.lo > 0 or d.hi < 0:
            return const(0)
        up, down = (self.relu(total([(1, d), (n, const(1))])) for n in (1, -1))
        return total([(1, up), (-2, self.relu(d)), (1, down)], 0, 1)

    def no(self, a):
        return total([(1, const(1)), (-1, a)], 0, 1)

    def both(self, *bits):
        return self.relu(total([(1, b) for b in bits] + [(1 - len(bits), const(1))], hi=1))

    def either(self, *bits):
        return self.no(self.both(*map(self.no, bits)))

    def is_true(self, a):
        return a if a.lo >= 0 and a.hi <= 1 else self.no(self.equal(a, const(0)))

    # ---- choosing ------------------------------------------------------------
    def choose(self, options):
        """options: [(bit, value)], exactly one bit is 1. The value that goes with it."""
        lo, hi = min(v.lo for _, v in options), max(v.hi for _, v in options)
        groups = {}                 # values that differ only by a constant share one gate
        for bit, v in options:
            groups.setdefault(tuple(sorted(v.terms.items())), []).append((bit, v))
        if len(groups) == 1:
            v = options[0][1]
            base = Sum(v.terms, 0, v.lo - v.bias, v.hi - v.bias)
            return total([(1, base)] + [(v.bias, bit) for bit, v in options], lo, hi)
        lo, parts = max(lo, 0), []              # nothing the machine stores is negative
        for terms, members in groups.items():
            parts += [(v.bias, bit) for bit, v in members]
            if terms:
                low = min(v.lo - v.bias for _, v in members)
                high = max(v.hi - v.bias for _, v in members)
                on = total([(1, bit) for bit, _ in members], 0, 1)
                if high - low > 255:            # a large factor on a bit made of several units: too large a sum
                    on = self.unit(on)
                gate = total([(1, Sum(dict(terms), 0, low, high)), (-low, const(1)),
                              (high - low, on), (low - high, const(1))], hi=high - low)
                parts += [(1, self.relu(gate)), (low, on)]
        return self.unit(total(parts, lo, hi))

    def one_of(self, x, k):
        """Is x exactly k? As a single unit, so that large tables stay exact."""
        return self.unit(self.equal(x, const(k)))

    def lookup(self, table, x):
        ks = range(max(x.lo, 0), min(x.hi, len(table) - 1) + 1)
        values = [table[k] for k in ks]
        return self.unit(total([(v, self.one_of(x, k)) for k, v in zip(ks, values) if v], min(values), max(values)))

    def lookup2(self, table, x, y):
        parts = [(v, self.both(self.one_of(x, i), self.one_of(y, j)))
                 for i, row in enumerate(table) if x.lo <= i <= x.hi
                 for j, v in enumerate(row) if v and y.lo <= j <= y.hi]
        # Only one part is ever on, but the check is for the case that all are: split a table that is too large.
        most, sums, size = max(map(max, table)), [[]], 0
        for v, bit in parts:
            size += v
            if size >= EXACT:
                sums, size = sums + [[]], v
            sums[-1].append((v, bit))
        return self.unit(total([(1, self.unit(total(s, 0, most))) for s in sums] if len(sums) > 1 else parts, 0, most))


class Compiler:
    """Follows the Python source, keeping a Sum for every variable and state slot."""

    BINARY = {ast.Add: 1, ast.Sub: -1}

    def __init__(self, module, limits):
        self.net = Network(limits)
        self.module = vars(module)
        self.functions = {f.name: f for f in ast.parse(inspect.getsource(module)).body
                          if isinstance(f, ast.FunctionDef)}

    def call(self, name, args):
        fn = self.functions[name]
        env = dict(zip([a.arg for a in fn.args.args], args))
        body = fn.body[1:] if ast.get_docstring(fn) else fn.body
        result = None
        if isinstance(body[-1], ast.Return):
            body, result = body[:-1], body[-1].value
        self.block(body, env)
        return self.value(result, env) if result is not None else const(0)

    # ---- statements ----------------------------------------------------------
    def block(self, statements, env):
        for st in statements:
            if isinstance(st, ast.If):
                self.branch(st, env)
            elif isinstance(st, ast.Assign) and len(st.targets) == 1:
                self.assign(st.targets[0], self.value(st.value, env), env)
            elif isinstance(st, ast.Expr) and isinstance(st.value, ast.Call):
                self.value(st.value, env)
            elif isinstance(st, ast.For):
                for k in range(*[self.value(a, env).bias for a in st.iter.args]):
                    env[st.target.id] = const(k)
                    self.block(st.body, env)
            else:
                raise SyntaxError(f"line {st.lineno}: the compiler does not know this statement")

    def branch(self, st, env):
        """An if/elif/else chain: follow every arm, then choose between the results."""
        arms, test_failed = [], []
        while True:
            test = self.net.is_true(self.value(st.test, env))
            arms.append((test, test_failed, st.body))
            test_failed = test_failed + [test]
            if len(st.orelse) == 1 and isinstance(st.orelse[0], ast.If):
                # A chain is flat: later tests may only read, so they can be worked out up front.
                st = st.orelse[0]
            else:
                arms.append((const(1), test_failed, st.orelse))
                break
        results = []
        for test, earlier, body in arms:
            # this arm runs if its test holds and no earlier one did
            bit = self.net.relu(total([(1, test)] + [(-1, e) for e in earlier], hi=1))
            if bit.constant and bit.bias == 0:
                continue
            after = {k: list(v) if isinstance(v, list) else v for k, v in env.items()}
            self.block(body, after)
            results.append((bit, after))
        for name in list(env):
            old = env[name]
            if isinstance(old, list):
                old[:] = [self.merge([(bit, after[name][i]) for bit, after in results]) for i in range(len(old))]
            else:
                env[name] = self.merge([(bit, after[name]) for bit, after in results])
        # a variable first set inside the arms exists afterwards only if every arm sets it
        for name in set.intersection(*[set(after) for _, after in results]) - set(env):
            env[name] = self.merge([(bit, after[name]) for bit, after in results])

    def merge(self, options):
        first = options[0][1].key()
        return options[0][1] if all(v.key() == first for _, v in options) else self.net.choose(options)

    def assign(self, target, value, env):
        if isinstance(target, ast.Name):
            env[target.id] = value
            return
        state, at = env[target.value.id], self.value(target.slice, env)
        if at.constant:
            state[at.bias] = value
        else:
            for k in range(at.lo, min(at.hi, len(state) - 1) + 1):
                here = self.net.equal(at, const(k))
                state[k] = self.merge([(here, value), (self.net.no(here), state[k])])

    # ---- expressions -----------------------------------------------------------
    def value(self, e, env):
        net = self.net
        if isinstance(e, ast.Constant):
            return const(e.value)
        if isinstance(e, ast.Name):
            return env[e.id] if e.id in env else const(self.module[e.id])
        if isinstance(e, ast.BinOp) and type(e.op) in self.BINARY:
            return total([(1, self.value(e.left, env)), (self.BINARY[type(e.op)], self.value(e.right, env))])
        if isinstance(e, ast.BoolOp):
            bits = [net.is_true(self.value(v, env)) for v in e.values]
            return reduce(net.both if isinstance(e.op, ast.And) else net.either, bits)
        if isinstance(e, ast.UnaryOp) and isinstance(e.op, ast.Not):
            return net.no(net.is_true(self.value(e.operand, env)))
        if isinstance(e, ast.Compare) and len(e.ops) == 1:
            a, b = self.value(e.left, env), self.value(e.comparators[0], env)
            return {ast.Eq: lambda: net.equal(a, b), ast.NotEq: lambda: net.no(net.equal(a, b)),
                    ast.Lt: lambda: net.less(a, b), ast.Gt: lambda: net.less(b, a),
                    ast.LtE: lambda: net.no(net.less(b, a)), ast.GtE: lambda: net.no(net.less(a, b))}[type(e.ops[0])]()
        if isinstance(e, ast.Call):
            args = [env[a.id] if isinstance(a, ast.Name) and isinstance(env.get(a.id), list)
                    else self.value(a, env) for a in e.args]
            return self.call(e.func.id, args)
        if isinstance(e, ast.Subscript):
            return self.subscript(e, env)
        raise SyntaxError(f"line {e.lineno}: the compiler does not know this expression")

    def subscript(self, e, env):
        at = self.value(e.slice, env)
        if isinstance(e.value, ast.Subscript):                       # TABLE[i][j]
            return self.net.lookup2(self.module[e.value.value.id], self.value(e.value.slice, env), at)
        if e.value.id in env:                                        # state[i]
            state = env[e.value.id]
            if at.constant:
                return state[at.bias]
            spots = range(at.lo, min(at.hi, len(state) - 1) + 1)
            return self.merge([(self.net.equal(at, const(k)), state[k]) for k in spots])
        table = self.module[e.value.id]                              # TABLE[i]
        return const(table[at.bias]) if at.constant else self.net.lookup(table, at)


def to_layers(net, outputs):
    """Units and output sums -> dense (weight, bias) pairs, one per layer.

    A unit needed further on than the next layer is carried there by a unit that copies it
    (values are never negative, so relu(x) is x).
    """
    reads = lambda u: net.sums[u - net.inputs].terms if u >= net.inputs else {}
    readers, todo = {}, [(u, None) for x in outputs for u in x.terms]     # unit -> who reads it
    while todo:
        u, reader = todo.pop()
        if u not in readers:
            todo += [(v, u) for v in reads(u)]
        readers.setdefault(u, set()).add(reader)                          # None: the final layer

    layer = {u: net.layer[u] for u in readers}
    depth = 1 + max(layer.values(), default=0)
    at = lambda reader: depth if reader is None else layer[reader]
    last_read = lambda u, besides=(): max((at(r) for r in readers[u] if r not in besides), default=0)

    # Computing a unit later saves copies of it, but keeps the units it reads alive for longer.
    # Move each one later while that saves at least as many copies as it adds.
    for u in sorted((u for u in layer if u >= net.inputs), key=layer.get, reverse=True):
        limit = min(map(at, readers[u])) - 1
        while layer[u] < limit and sum(last_read(v, (u,)) <= layer[u] for v in reads(u)) <= 1:
            layer[u] += 1

    layers, before = [], {u: u for u in range(net.inputs)}
    for n in range(1, depth + 1):
        if n < depth:
            here = sorted(u for u in layer if layer[u] <= n < last_read(u))
            rows = [net.sums[u - net.inputs] if layer[u] == n else Sum({u: 1}, 0, 0, 0) for u in here]
        else:
            here, rows = [], outputs
        weight, bias = np.zeros((len(rows), len(before)), np.float32), np.zeros(len(rows), np.float32)
        for r, x in enumerate(rows):
            net.check_exact(x)
            bias[r] = x.bias
            for u, c in x.terms.items():
                weight[r, before[u]] = c
        layers.append((torch.from_numpy(weight), torch.from_numpy(bias)))
        before = {u: i for i, u in enumerate(here)}
    return layers


class Layer(torch.nn.Module):
    """relu(weight @ x + bias). Nearly every weight is 0, so only the others are stored and used:
    weight[k] goes from unit reads[k] of the layer before to unit row[k] of this one."""

    def __init__(self, weight, bias):
        super().__init__()
        row, reads = weight.nonzero(as_tuple=True)
        self.register_buffer("row", row)
        self.register_buffer("reads", reads)
        self.weight = torch.nn.Parameter(weight[row, reads][:, None], requires_grad=False)
        self.bias = torch.nn.Parameter(bias[:, None], requires_grad=False)

    def forward(self, x):
        y = self.bias.expand(-1, x.shape[1]).clone()
        return y.index_add_(0, self.row, x.index_select(0, self.reads) * self.weight).relu_()


class MachineNet(torch.nn.Module):
    """The compiled machine. State and phone in, next state out; run it once per tick."""

    def __init__(self, layers):
        super().__init__()
        self.layers = torch.nn.ModuleList(Layer(weight, bias) for weight, bias in layers)

    def stats(self):
        weights = sum(l.weight.numel() + int((l.bias != 0).sum()) for l in self.layers)
        return (f"{len(self.layers)} layers, {sum(len(l.bias) for l in self.layers)} units, "
                f"{weights} weights that are not zero, 0 training")

    @torch.inference_mode()
    def forward(self, state, phone):
        """state: [batch, G.WIDTH], phone: [batch]. Both whole numbers held as float32."""
        x = torch.cat([state, phone[:, None]], dim=1).T
        for layer in self.layers:
            x = layer(x)
        return x.T

    def new_state(self, batch=1):
        return torch.tensor([G.new_state()] * batch, dtype=torch.float32)

    @cached_property
    def plain(self):
        """The same weights as NumPy arrays."""
        return [tuple(t.numpy() for t in (l.row, l.reads, l.weight[:, 0].double(), l.bias[:, 0].double()))
                for l in self.layers]

    def step(self, state, phone):
        """`forward` for a single state, in NumPy, which does the same sums in a third of the time."""
        x = np.append(state, phone)
        for row, reads, weight, bias in self.plain:
            x = np.maximum(np.bincount(row, x[reads] * weight, len(bias)) + bias, 0)
        return x

    def run_one(self, phones, state):
        """`run` for a single sequence. Once a tick changes nothing, repeating it would not either: skip it."""
        state, written, still = state[0].double().numpy(), [], None
        for phone in phones[0].tolist():
            for _ in range(G.TICKS):
                if phone != still:
                    before, state = state, self.step(state, phone)
                    still = phone if np.array_equal(state, before) else None
                written.append((state[G.OUT], state[G.ERROR]))
        pieces, errors = torch.tensor(written, dtype=torch.float32).reshape(-1, 2).T
        return pieces[None], errors[None], torch.tensor(state[None], dtype=torch.float32)

    def run(self, phones, state=None):
        """phones: [batch, frames] -> (pieces [batch, ticks], errors [batch, ticks], state)."""
        phones = torch.as_tensor(phones, dtype=torch.float32)
        state = self.new_state(len(phones)) if state is None else state
        if len(phones) == 1:
            return self.run_one(phones, state)
        pieces, errors = [], []
        for frame in phones.T:
            for _ in range(G.TICKS):
                state = self(state, frame)
                pieces.append(state[:, G.OUT])
                errors.append(state[:, G.ERROR])
        if not pieces:
            return torch.zeros(len(phones), 0), torch.zeros(len(phones), 0), state
        return torch.stack(pieces, 1), torch.stack(errors, 1), state


def compile_machine():
    limits = G.LIMITS + [len(G.PHONES) - 1]
    compiler = Compiler(G, limits)
    state = [compiler.net.input(i) for i in range(G.WIDTH)]
    compiler.call("tick", [state, compiler.net.input(G.WIDTH)])
    return MachineNet(to_layers(compiler.net, state))


class Dictation:
    """Acoustic logits in, code out: greedy choice per frame, then the compiled machine."""

    def __init__(self, vocab, net=None):
        """vocab: the acoustic model's symbols -> their column in the logits."""
        self.net = net or compile_machine()
        self.phone_of = torch.zeros(max(vocab.values()) + 1, dtype=torch.float32)
        for symbol, column in vocab.items():
            self.phone_of[column] = G.phone_code(symbol)
        self.reset()

    def reset(self):
        self.state = self.net.new_state()

    def phones(self, logits):
        """logits: [1, frames, vocabulary] -> phone codes [1, frames]"""
        return self.phone_of[logits.argmax(-1).cpu()]

    def feed(self, logits):
        """logits: [1, frames, vocabulary] -> list of (code written, error message)."""
        return self._step(self.phones(logits))

    def flush(self):
        """Enough silence to finish whatever can be finished."""
        return self._step(torch.zeros(1, G.FLUSH_FRAMES))

    def _step(self, phones):
        pieces, errors, self.state = self.net.run(phones, self.state)
        return [(G.PIECES[int(p)], G.ERRORS[int(e)]) for p, e in zip(pieces[0], errors[0]) if p or e]

    @property
    def status(self):
        """(state name, how many things are open)"""
        s = [int(x) for x in self.state[0]]
        open_now = [k for k in range(1, s[G.SP] + 1) if s[G.SINCE + k] == 0]     # the others closed by themselves
        return G.STATES[s[G.STATE]], len(open_now)
