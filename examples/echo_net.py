"""A tiny example network you can add with:  voicewired add echo examples/echo_net.py

Any .py file works as long as it defines this one function. Put a real model
behind it: load weights, call another local server, anything.
"""


def speech_to_code(wav_bytes, language, instructions):
    seconds = (len(wav_bytes) - 44) / 2 / 16000
    return f"// heard {seconds:.1f} seconds of audio; asked for {language}"
