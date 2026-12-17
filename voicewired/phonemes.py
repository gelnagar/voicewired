"""Stage one of the sounds-first backend: speech -> phonemes.

A wav2vec2 model trained to output speech sounds (IPA phonemes) and nothing
else. It has no word list and no idea what code is. What it writes down is
pronunciation only.
"""
import json

import numpy as np

MODEL = "facebook/wav2vec2-lv-60-espeak-cv-ft"
PAUSE = "/"
PAUSE_FRAMES = 10        # 0.2 s of silence between sounds is written as a pause

# IPA -> plain letters, so the sounds can be read by people and by a language
# model that was trained on ordinary text. Sound for sound, no word knowledge.
RESPELL = {
    "iː": "ee", "i": "ee", "ɪ": "i", "eɪ": "ay", "ɛ": "e", "æ": "a", "ɑː": "ah", "ɑ": "ah",
    "ɔː": "aw", "ɔ": "aw", "oʊ": "oh", "ʊ": "uu", "uː": "oo", "u": "oo", "ʌ": "u",
    "ə": "uh", "ɐ": "uh", "ɚ": "er", "ɜː": "er", "aɪ": "eye", "aʊ": "ow", "ɔɪ": "oy",
    "əl": "ul", "ɹ": "r", "ɾ": "d", "ʃ": "sh", "ʒ": "zh", "θ": "th", "ð": "dh", "ŋ": "ng",
    "tʃ": "ch", "dʒ": "j", "j": "y", "ɡ": "g", "oːɹ": "or", "ɑːɹ": "ar", "ɛɹ": "air",
    "ɪɹ": "eer", "ʊɹ": "oor", "aɪɚ": "ire", "ɔːɹ": "or", "n̩": "n", "ʔ": "", "ᵻ": "i",
}


def respell(phonemes):
    """['oʊ', 'p', 'ə', 'n'] -> 'oh-p-uh-n'. Pauses split it into groups."""
    groups, current = [], []
    for p in phonemes:
        if p == PAUSE:
            if current:
                groups.append("-".join(current))
            current = []
            continue
        letters = RESPELL.get(p, p.replace("ː", ""))
        if letters:
            current.append(letters)
    if current:
        groups.append("-".join(current))
    return " / ".join(groups)


def ctc_decode(ids, blank, names, pause_frames=PAUSE_FRAMES):
    """Per-frame best guesses -> phoneme list: merge repeats, drop blanks, mark pauses."""
    out, prev, last_frame = [], None, None
    for frame, i in enumerate(ids):
        if i != blank and i != prev:
            if last_frame is not None and frame - last_frame >= pause_frames:
                out.append(PAUSE)
            out.append(names[i])
        if i != blank:
            last_frame = frame
        prev = i
    return out


class PhonemeModel:
    """Loads on first use. Needs: pip install torch transformers"""

    def __init__(self, model=MODEL):
        self.name, self.model = model, None

    def load(self):
        if self.model is not None:
            return
        try:
            import torch
            from huggingface_hub import hf_hub_download
            from transformers import Wav2Vec2ForCTC
        except ImportError as e:
            raise RuntimeError(f"the phoneme stage needs extra libraries ({e}). "
                               'Run: pip install -e ".[phoneme]"') from None
        self.torch = torch
        self.model = Wav2Vec2ForCTC.from_pretrained(self.name).eval()
        vocab = json.load(open(hf_hub_download(self.name, "vocab.json"), encoding="utf-8"))
        self.names = {i: p for p, i in vocab.items()}
        self.blank = self.model.config.pad_token_id
        torch.set_num_threads(max(1, torch.get_num_threads() // 2))   # stay cool

    def phonemes(self, samples):
        """int16 samples at 16 kHz -> list of phonemes, with '/' at pauses."""
        self.load()
        x = np.asarray(samples, dtype=np.float32)
        if len(x) < 400:
            return []
        x = (x - x.mean()) / (x.std() + 1e-7)
        with self.torch.no_grad():
            ids = self.model(self.torch.from_numpy(x)[None]).logits[0].argmax(-1).tolist()
        return ctc_decode(ids, self.blank, self.names)
