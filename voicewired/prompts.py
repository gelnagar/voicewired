"""The instruction that goes to the model alongside the audio."""

TEMPLATE = ("The speaker is saying code out loud. Sometimes they describe what they want in "
            "plain language; write the {name} code they mean. Sometimes they dictate it literally, "
            "naming symbols such as open paren, close paren, dot, comma, quote, equals, underscore, "
            "bracket, colon or new line; then write exactly those characters and names, and do not "
            "add or change anything they did not say. {examples}{hint} "
            "Output only the code, with no explanation and no Markdown fences.")


LITERAL = ("The speaker is dictating {name} code literally, naming each symbol. Write exactly "
           "the characters and names they say and nothing more. {examples}"
           "Output only the code, with no explanation and no Markdown fences.")


def instructions(cfg, language=None, literal=False):
    language = language or cfg["language"]
    try:
        lang = cfg["languages"][language]
    except KeyError:
        known = ", ".join(sorted(cfg["languages"]))
        raise ValueError(f"unknown language {language!r}; known: {known}") from None
    name = lang.get("name", language)
    examples = " ".join(f'"{said}" is {code}' for said, code in lang.get("examples", []))
    if examples:
        examples = f"Examples of literal dictation: {examples} "
    if literal:
        return name, " ".join(LITERAL.format(name=name, examples=examples).split())
    text = TEMPLATE.format(name=name, hint=lang.get("hint", ""), examples=examples)
    return name, " ".join(text.split())


def clean_code(text):
    """Models often wrap code in ``` fences even when told not to. Remove them."""
    lines = text.strip().splitlines()
    if lines and lines[0].startswith("```"):
        lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
    return "\n".join(lines).strip()
