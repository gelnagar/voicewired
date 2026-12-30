"""The index page must follow the same rules as the engine, and list what the engine knows."""
import json
import random
import re
import shutil
import subprocess

import pytest

import main
from speech import SILENCE_1S, program
from voicewired import grammar_source as G
from voicewired import rules_page

RUN = """
const lists = JSON.parse(require('fs').readFileSync(0, 'utf8'));
console.log(JSON.stringify(lists.map(tokens => {
  const s = [...START], out = [];
  for (const token of tokens) {
    push_token(s, token);
    for (let t = 0; t < 60 && s[QUEUED] > 0; t++) {
      count_written(s); s[OUT] = 0; s[ERROR] = 0; write(s);
      out.push(s[OUT], s[ERROR]);
    }
  }
  return [out, s];
})));
"""


def write_tokens(tokens):
    s, out = G.new_state(), []
    for token in tokens:
        G.push_token(s, token)
        for _ in range(60):
            if s[G.QUEUED] == 0:
                break
            G.count_written(s)
            s[G.OUT] = s[G.ERROR] = 0
            G.write(s)
            out += [s[G.OUT], s[G.ERROR]]
    return [out, s]


@pytest.mark.skipif(not shutil.which("node"), reason="needs Node.js")
def test_the_page_writes_exactly_what_the_engine_writes(tmp_path):
    rng = random.Random(7)
    lists = [[G.END if w == SILENCE_1S else G.TOKEN[w] for w in program(rng, 2)[0]] + [G.END] for _ in range(300)]
    lists += [[rng.randrange(1, len(G.TOKENS)) for _ in range(30)] for _ in range(300)]        # nonsense too
    script = tmp_path / "run.js"
    script.write_text(rules_page.machine() + RUN, encoding="utf-8")
    result = subprocess.run(["node", script], input=json.dumps(lists), capture_output=True, text=True, check=True)
    assert json.loads(result.stdout) == [write_tokens(tokens) for tokens in lists]


def test_every_example_is_understood_and_finishes():
    said = rules_page.spoken_words()
    for say, _ in rules_page.EXAMPLES:
        for two in rules_page.SAID.values():
            say = say.replace(two, two.replace(" ", "_"))
        out, state = write_tokens([said[w.replace("_", " ")] for w in say.split()] + [G.END])
        assert not any(out[1::2]) and state[G.SP] == 0, say


def test_the_page_lists_everything_and_opens(monkeypatch, tmp_path, capsys):
    page = rules_page.build()
    data = json.loads(re.search(r"const DATA = (.*);\n", page).group(1))
    assert len(data["functions"]) == len(G.FUNCTIONS) and len(data["methods"]) == len(G.METHODS)
    assert {*data["names"], *data["letters"]} == set(G.WORDS) and len(data["numbers"]) == 11
    assert set(data["said"].values()) >= {G.TOKEN[t] for t in [*G.COMMANDS, *G.WORDS]}
    assert "/*" not in page.split("<script>")[1]
    opened = []
    monkeypatch.setattr(rules_page.webbrowser, "open", opened.append)
    monkeypatch.setattr(rules_page.tempfile, "gettempdir", lambda: str(tmp_path))
    main.main(["--rules"])
    assert opened[0].startswith("file://") and "voicewired-rules.html" in capsys.readouterr().out
