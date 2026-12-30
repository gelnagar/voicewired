"""The index of everything you can say, as one web page: `python main.py --rules`.

The lists come from grammar_source.py. So does the "try it" box: the functions that write code
are translated to JavaScript line by line, so the page follows the same rules as the engine.
"""
import ast
import inspect
import json
import tempfile
import webbrowser
from pathlib import Path

from . import grammar_source as G
from .macos_runtime import CHARACTER_SECONDS

TEMPLATE = Path(__file__).with_name("rules.html")
SAID = {"NEWLINE": "new line", "DIVIDE": "divided by"}         # the other commands are said as they are spelled
NUMBERS = {**G.DIGIT_WORDS, "4": "four"}

# what you say, and why it comes out as it does
EXAMPLES = [
    ("length x plus one", "<b>length</b> takes one value and closes by itself."),
    ("length x plus one done", "<b>done</b> says where it ends instead, so everything up to there goes inside."),
    ("items at zero", "<b>at</b> opens square brackets around the next word."),
    ("items at i plus one done", "With <b>done</b>, more than one word fits between the brackets."),
    ("self count", "Two names in a row get a period between them."),
    ("items append x plus one", "A method gets its period and parentheses. <b>append</b> runs to the end of the line."),
    ("print total", "<b>print</b> also runs to the end of the line."),
    ("print length items done comma count", "Say <b>comma</b> between values."),
    ("name equals string hello world done", "Quotes go around everything between <b>string</b> and <b>done</b>."),
    ("x equals integer total divided by length items done done",
     "Each <b>done</b> goes with the latest bracket that has not had one: first length, then integer."),
    ("total equals max of a comma b", "<b>of</b> after a name calls it. This works for any function."),
    ("x equals sorted set items", "Functions can follow each other."),
    ("for i in range length of set", "Headers get their colon and indentation. After <b>length</b>, <b>set</b> is the name s."),
    ("def add of a comma b return a plus b", "The next statement can follow without a pause."),
    ("snake max value equals three", "<b>snake</b> and <b>camel</b> join the names that follow."),
    ("x equals lit sum", "<b>lit</b> writes a word as it is, instead of what it does."),
]


def javascript(function):
    """A function of grammar_source.py -> the same function in JavaScript."""
    tree = ast.parse(inspect.getsource(function)).body[0]
    compare = {ast.Eq: "===", ast.NotEq: "!==", ast.Lt: "<", ast.LtE: "<=", ast.Gt: ">", ast.GtE: ">="}

    def value(e):
        if isinstance(e, ast.Constant):
            return json.dumps(e.value)
        if isinstance(e, ast.Name):
            return e.id
        if isinstance(e, ast.BinOp):
            return f"({value(e.left)} {'+' if isinstance(e.op, ast.Add) else '-'} {value(e.right)})"
        if isinstance(e, ast.BoolOp):
            return "(" + (" && " if isinstance(e.op, ast.And) else " || ").join(map(value, e.values)) + ")"
        if isinstance(e, ast.UnaryOp) and isinstance(e.op, ast.Not):
            return f"!{value(e.operand)}"
        if isinstance(e, ast.Compare) and len(e.ops) == 1:
            return f"({value(e.left)} {compare[type(e.ops[0])]} {value(e.comparators[0])})"
        if isinstance(e, ast.Subscript):
            return f"{value(e.value)}[{value(e.slice)}]"
        if isinstance(e, ast.Call):
            return f"{e.func.id}({', '.join(map(value, e.args))})"
        raise SyntaxError(f"no JavaScript for {ast.dump(e)}")

    def block(statements):
        out = []
        for st in statements:
            if isinstance(st, ast.If):
                out.append(f"if ({value(st.test)}) {{ {block(st.body)} }}"
                           + (f" else {{ {block(st.orelse)} }}" if st.orelse else ""))
            elif isinstance(st, ast.Assign):
                out.append(f"{value(st.targets[0])} = {value(st.value)};")
            elif isinstance(st, ast.For):
                k, args = st.target.id, [value(a) for a in st.iter.args]
                start, stop = args if len(args) == 2 else ("0", args[0])
                out.append(f"for ({k} = {start}; {k} < {stop}; {k}++) {{ {block(st.body)} }}")
            elif isinstance(st, ast.Return):
                out.append(f"return {value(st.value)};")
            elif isinstance(st, ast.Expr):
                if isinstance(st.value, ast.Call):
                    out.append(value(st.value) + ";")
            else:
                raise SyntaxError(f"no JavaScript for {ast.dump(st)}")
        return " ".join(out)

    params = [a.arg for a in tree.args.args]
    local = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)} - set(params)
    declare = f"let {', '.join(sorted(local))}; " if local else ""
    return f"function {tree.name}({', '.join(params)}) {{ {declare}{block(tree.body)} }}"


def machine():
    """The writing half of the engine in JavaScript: its functions, and the numbers and tables they use."""
    todo, functions, constants = ["count_written", "write", "push_token"], {}, {"OUT", "ERROR", "SILENCE", "END"}
    while todo:
        name = todo.pop()
        if name in functions:
            continue
        functions[name] = javascript(getattr(G, name))
        for n in ast.walk(ast.parse(inspect.getsource(getattr(G, name)))):
            if isinstance(n, ast.Name) and hasattr(G, n.id):
                if callable(getattr(G, n.id)):
                    todo.append(n.id)
                else:
                    constants.add(n.id)
    values = [f"const {c} = {json.dumps(getattr(G, c))};" for c in sorted(constants | {"PIECES", "ERRORS", "LEFT", "RIGHT"})]
    return "\n".join(values + list(functions.values()) + [f"const START = {json.dumps(G.new_state())};"])


def spoken_words():
    """What is said -> token number."""
    said = {SAID.get(c, G.SPELLING[c]): G.TOKEN[c] for c in G.COMMANDS}
    said.update({w: G.TOKEN[w] for w in G.WORDS})
    for number, word in NUMBERS.items():
        said[word] = said[number] = G.TOKEN["FOR" if number == "4" else number]
    return said


def listing():
    """Everything the page lists."""
    closes = {G.ONE: "after one value", G.RUN: "at the end of the line", G.WHOLE: "nothing goes inside"}
    row = lambda c, how: dict(say=SAID.get(c, G.SPELLING[c]), writes=how[0], closes=closes[how[1]],
                              most=how[2])
    letters = [w for w in G.WORDS if len(w) == 1]
    signs = [(c, G.PIECES[G.OPERATOR[G.TOKEN[c]]].strip()) for c in ("PLUS", "MINUS", "TIMES", "DIVIDE")]
    return dict(
        examples=[dict(say=say, why=why) for say, why in EXAMPLES],
        functions=[row(c, how) for c, how in G.FUNCTIONS.items()],
        methods=[row(c, how) for c, how in G.METHODS.items()],
        signs=[dict(say=SAID.get(c, G.SPELLING[c]), writes=w) for c, w in signs + [("EQUALS", "="), ("COMMA", ",")]],
        statements=[dict(say="for … in …", writes="for … in …:"), dict(say="def … of …", writes="def …(…):"),
                    dict(say="return …", writes="return …"), dict(say="new line", writes="ends the line"),
                    dict(say="dedent", writes="steps out one level")],
        names=[w for w in G.WORDS if len(w) > 1], letters=letters, numbers=list(NUMBERS.values()),
        said=spoken_words())


def build():
    page = TEMPLATE.read_text(encoding="utf-8")
    data = json.dumps(listing(), ensure_ascii=False).replace("</", "<\\/")
    return (page.replace("/*MACHINE*/", machine().replace("</", "<\\/")).replace("/*DATA*/", f"const DATA = {data};")
            .replace("/*CHARACTER*/12", str(round(CHARACTER_SECONDS * 1000))))


def show():
    """Write the page to a file and open it in the browser. -> its path"""
    path = Path(tempfile.gettempdir()) / "voicewired-rules.html"
    path.write_text(build(), encoding="utf-8")
    webbrowser.open(path.as_uri())
    return path
