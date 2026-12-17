"""The instruction that goes to the model alongside the audio."""

TEMPLATE = ("The speaker is describing code out loud in plain language. "
            "Write the {name} code they mean. {hint} "
            "Output only the code, with no explanation and no Markdown fences.")


def instructions(cfg, language=None):
    language = language or cfg["language"]
    try:
        lang = cfg["languages"][language]
    except KeyError:
        known = ", ".join(sorted(cfg["languages"]))
        raise ValueError(f"unknown language {language!r}; known: {known}") from None
    name = lang.get("name", language)
    return name, TEMPLATE.format(name=name, hint=lang.get("hint", "")).replace("  ", " ")


def clean_code(text):
    """Models often wrap code in ``` fences even when told not to. Remove them."""
    lines = text.strip().splitlines()
    if lines and lines[0].startswith("```"):
        lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
    return "\n".join(lines).strip()
