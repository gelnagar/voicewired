"""The compiled network must do exactly what grammar_source.py does. Not nearly: exactly."""
import ast
import copy
import random

import pytest
import torch

from speech import frames, program
from voicewired import compiler
from voicewired import grammar_source as G

BENCHMARK = "f ɔːɹ aɪ ɪ n ɹ eɪ n dʒ l ɛ ŋ θ ʌ v s ɛ t"


@pytest.fixture(scope="module")
def net():
    return compiler.compile_machine()


def sequences():
    """500 made-up phoneme sequences: real programs, word salad, slurred programs and noise."""
    rng, out = random.Random(2026), []
    for _ in range(200):
        out.append(frames(program(rng, rng.randint(1, 2))[0], rng))
    for _ in range(120):
        out.append(frames([rng.choice([*G.COMMANDS, *G.NUMBERS, *G.WORDS]) for _ in range(rng.randint(5, 25))], rng))
    for _ in range(100):
        out.append(frames(program(rng, 1)[0], rng, sloppy=True))
    for _ in range(80):              # no blanks at all, a new sound every frame: faster than speech can be
        out.append([rng.randrange(len(G.PHONES)) for _ in range(rng.randint(20, 150))])
    return sorted((s + [G.BLANK] * G.FLUSH_FRAMES for s in out), key=len, reverse=True)


def reference(seq):
    """Every state the source goes through, one per tick."""
    s, trace = G.new_state(), []
    for phone in seq:
        for _ in range(G.TICKS):
            G.tick(s, phone)
            trace.append(list(s))
    return trace


PARTS = 4                            # so that they can run side by side: pytest -n 4


@pytest.mark.parametrize("part", range(PARTS))
def test_500_sequences_match_bit_for_bit(net, part):
    seqs = sequences()
    assert len(seqs) == 500
    seqs = seqs[part::PARTS]
    traces = [torch.tensor(reference(s), dtype=torch.float32) for s in seqs]        # tick, state

    state, pieces = net.new_state(len(seqs)), [[] for _ in seqs]
    for t in range(len(traces[0])):
        running = sum(len(trace) > t for trace in traces)          # longest first, so the others have ended
        phones = torch.tensor([s[t // G.TICKS] for s in seqs[:running]], dtype=torch.float32)
        state = net(state[:running], phones)
        want = torch.stack([trace[t] for trace in traces[:running]])
        assert torch.equal(state, want), f"first difference at tick {t}"             # the whole state, no rounding
        for i, piece in enumerate(state[:, G.OUT].tolist()):
            if piece:
                pieces[i].append(int(piece))

    # One at a time, as in live use, the network runs in NumPy instead of PyTorch. Every fifth, to save time.
    for seq, trace in list(zip(seqs, traces))[::5]:
        one_pieces, one_errors, last = net.run([seq])
        assert torch.equal(one_pieces[0], trace[:, G.OUT]) and torch.equal(one_errors[0], trace[:, G.ERROR])
        assert torch.equal(last[0], trace[-1])

    written = [G.render(p) for p in pieces]
    assert written == [G.render(G.run(s)[0]) for s in seqs]

    # The comparison means something only if the sequences go everywhere the machine can go.
    seen = torch.cat(traces)
    assert (seen.amin(0) >= 0).all() and (seen.amax(0) <= torch.tensor(G.LIMITS)).all()
    assert set(seen[:, G.STATE].tolist()) == set(range(len(G.STATES)))
    assert set(seen[:, G.LAST].tolist()) == set(range(len(G.LASTS)))
    assert any(G.LEFT in G.PIECES[p] for p in set(seen[:, G.OUT].int().tolist()))       # "done" moved a bracket
    assert set(seen[:, G.KIND:G.KIND + G.DEPTH + 1].unique().tolist()) == set(range(len(G.KINDS)))
    assert {G.E_UNKNOWN, G.E_MISFIT} <= set(seen[:, G.ERROR].tolist())
    assert sum(map(bool, written)) > 400 / PARTS and len(set(written)) > 350 / PARTS


def test_edges_the_random_sequences_may_miss(net):
    """Full stack, deepest indentation, every word, and every way of giving up on a word."""
    say = lambda words: frames(words.split(), random.Random(1))
    # a few words per sequence: they run side by side, so short ones finish sooner
    few = lambda each, words: [say(" NEWLINE ".join(each.format(w) for w in words[i::len(words) // 4]))
                               for i in range(len(words) // 4)]
    in_string = [w for w in [*G.COMMANDS, *G.NUMBERS] if w != "DONE"]
    seqs = [say(" ".join(["CALL_RANGE"] * 10) + " 1"),
            say("CALL_LEN x" + " PLUS message" * 9 + " DONE"),
            say("x EQUALS " + "CALL_LEN CALL_SUM CALL_INT CALL_FLOAT CALL_SORTED CALL_LEN x PLUS 1" + " DONE" * 8),
            say(" PLUS ".join(["items AT 1"] * 9) + " DONE" * 9),
            *few("a {} b COMMA c DONE EQUALS 1", list(G.METHODS)),
            *few("{} b COMMA c DONE x EQUALS 1", list(G.FUNCTIONS)),
            *few("STRING {} LITERAL DONE DONE", in_string),
            say(" ".join(["FOR i IN x"] * 9) + " x NEWLINE" + " DEDENT" * 9),
            *few("{}", list(G.WORDS)),
            *([p for path in list(G.SPOKEN)[i::60] for c in path[:-1] + (2,) for p in (c, 0)] for i in range(60))]
    longest = max(map(len, seqs)) + G.FLUSH_FRAMES
    seqs = [s + [0] * (longest - len(s)) for s in seqs]
    pieces, errors, state = net.run(seqs)
    for i, seq in enumerate(seqs):
        trace = torch.tensor(reference(seq), dtype=torch.float32)
        assert torch.equal(pieces[i], trace[:, G.OUT]) and torch.equal(errors[i], trace[:, G.ERROR])
        assert torch.equal(state[i], trace[-1])
        assert (trace <= torch.tensor(G.LIMITS)).all()
    assert (errors == G.E_DEPTH).any() and (errors == G.E_FAR).any()


def test_the_benchmark_through_the_network_from_logits(net):
    vocab = {"<pad>": 0, **{p: i + 1 for i, p in enumerate(sorted({*G.PHONES[2:], *G.SAME_SOUND}))}}
    ids = []
    for p in BENCHMARK.split():
        ids += [vocab[p]] * 2 + [0] * 2
    logits = torch.full((1, len(ids), len(vocab)), -5.0)
    logits[0, range(len(ids)), ids] = 5.0
    d = compiler.Dictation(vocab, net)
    written = d.feed(logits[:, :30]) + d.feed(logits[:, 30:])       # in two parts, as when streaming
    assert d.status == ("STATE_CALL_ARG", 3)                        # still open: the for header, range( and len(
    written += d.flush()
    code = "".join(piece for piece, _ in written)
    assert code == "for i in range(len(s)):\n  " and not any(e for _, e in written)
    ast.parse(code + "pass")


def test_weights_are_whole_numbers_and_come_from_the_source(net, monkeypatch):
    assert all(torch.equal(p, p.round()) for p in net.parameters())
    assert all(not p.requires_grad for p in net.parameters())
    # change one rule in the source and the compiled network changes with it
    one_less = [room - (i == G.TOKEN["CALL_RANGE"]) for i, room in enumerate(G.OPENS_ROOM)]
    monkeypatch.setattr(G, "OPENS_ROOM", one_less)
    changed = compiler.compile_machine()
    seq = [frames("FOR i IN CALL_RANGE 1 COMMA n COMMA 2".split(), random.Random(1)) + [0] * G.FLUSH_FRAMES]
    text = lambda n: G.render(int(p) for p in n.run(seq)[0][0] if p)
    assert text(net) == "for i in range(1, n, 2):\n  "
    assert text(changed).startswith("for i in range(1, n)")


def test_parity_would_notice_one_wrong_weight(net):
    broken = copy.deepcopy(net)
    vars(broken).pop("plain", None)
    last = broken.layers[-1]
    last.weight[(last.row == G.OUT).nonzero()[0]] += 1
    seq = [frames("FOR i IN CALL_RANGE 1".split(), random.Random(1)) + [0] * G.FLUSH_FRAMES]
    for sequences in (seq, seq * 2):                                # in NumPy, and in PyTorch
        assert not torch.equal(broken.run(sequences)[0], net.run(sequences)[0])


def test_the_compiler_refuses_what_it_cannot_compile_exactly(tmp_path, monkeypatch):
    path = tmp_path / "too_clever.py"
    path.write_text("def tick(s, phone):\n    while phone:\n        s[0] = 1\n")
    monkeypatch.syspath_prepend(tmp_path)
    import too_clever
    c = compiler.Compiler(too_clever, [5, 5])
    with pytest.raises(SyntaxError):
        c.call("tick", [[c.net.input(0)], c.net.input(1)])
    with pytest.raises(AssertionError):
        big = compiler.total([(2 ** 23, c.net.input(0)), (-1, compiler.const(1))])
        c.net.relu(big)


def test_a_table_too_large_for_one_exact_sum_is_split():
    """As the word finder becomes when somebody's voice adds many pronunciations."""
    size = 60
    table = [[4 * (size * i + j) + 1 for j in range(size)] for i in range(size)]
    assert sum(map(sum, table)) > compiler.EXACT
    small = compiler.Network([size - 1, size - 1])
    found = small.lookup2(table, small.input(0), small.input(1))
    x = torch.cartesian_prod(torch.arange(size), torch.arange(size)).float().T
    for weight, bias in compiler.to_layers(small, [found]):
        x = compiler.Layer(weight, bias)(x)
    assert torch.equal(x[0], torch.tensor(table).flatten().float())
