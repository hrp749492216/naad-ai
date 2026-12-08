import os

"""Independently localize words from existing role-labeled transcripts, without using either diarizer."""
from collections import Counter
from difflib import SequenceMatcher
import json
import re
import unicodedata

import torch
from transformers import AutoModelForCTC, Wav2Vec2FeatureExtractor
from infer import HERE, decode, write


def canon(s):
    return re.sub(r"[^a-z]", "", unicodedata.normalize("NFKD", s.lower()))


def source_words(path):
    data = path.read_bytes()
    txt = (
        data.decode("utf-16")
        if data.startswith((b"\xff\xfe", b"\xfe\xff"))
        else data.decode("utf-8-sig", errors="replace")
    )
    words, roles, role = [], [], None
    for line in txt.splitlines():
        line = line.strip()
        tag = re.match(r"^([DP])\s*:\s*", line, re.I)
        if tag:
            role = tag[1].upper()
            line = line[tag.end() :]
        if role:
            for w in re.findall(r"[A-Za-z]+(?:['’\-][A-Za-z]+)*", line):
                words.append(canon(w))
                roles.append(role)
    assert set(roles) == {"D", "P"}, path
    return words, roles


def acoustic_words(ids, vocab):
    units = []
    word = []
    begin = end = None
    prev = None

    def finish():
        if not word:
            return
        v = canon("".join(word))
        if v:
            units.append((v, (begin + end) / 2))

    for i, token in enumerate(ids):
        c = vocab[token]
        if c == "|":
            finish()
            word = []
            begin = end = None
        elif len(c) == 1 and (c.isalpha() or c == "'"):
            if begin is None:
                begin = 0.0125 + i * 0.02
            end = 0.0125 + i * 0.02
            if token != prev:
                word.append(c)
        prev = token
    finish()
    return units


def unique_grams(seq):
    return Counter(tuple(seq[i : i + 5]) for i in range(len(seq) - 4))


def main():
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    torch.set_num_interop_threads(1)
    folder = HERE / "anchor-model"
    out = HERE / "anchors"
    out.mkdir(exist_ok=True)
    vocab = {i: k for k, i in json.loads((folder / "vocab.json").read_text()).items()}
    proc = Wav2Vec2FeatureExtractor.from_pretrained(folder)
    model = (
        AutoModelForCTC.from_pretrained(folder, dtype=torch.float32, use_kernels=False)
        .to("cuda")
        .eval()
    )
    for i, path in enumerate(
        sorted((HERE / "data/Data/Audio Recordings").glob("*.mp3")), 1
    ):
        dest = out / (path.stem + ".json")
        if dest.exists():
            continue
        wave = decode(path)
        n = min(len(wave), 60 * 16000)
        start = (len(wave) - n) // 2
        src, roles = source_words(
            HERE / "data/Data/Clean Transcripts" / (path.stem + ".txt")
        )
        with torch.inference_mode():
            val = proc(
                wave[start : start + n], return_tensors="pt", sampling_rate=16000
            ).input_values.to("cuda")
            ids = model(input_values=val).logits[0].argmax(-1).cpu().tolist()
        found = acoustic_words(ids, vocab)
        phrase = [r[0] for r in found]
        sc, ac = unique_grams(src), unique_grams(phrase)
        kept = {}
        for h, a, size in SequenceMatcher(
            None, src, phrase, autojunk=False
        ).get_matching_blocks():
            for j in range(size - 4):
                gram = tuple(phrase[a + j : a + j + 5])
                if sc[gram] != 1 or ac[gram] != 1:
                    continue
                for k in range(j, j + 5):
                    kept[a + k] = (
                        round(start / 16000 + found[a + k][1], 5),
                        roles[h + k],
                        h + k,
                    )
        write(
            dest,
            dict(
                visit=path.stem,
                span_s=[start / 16000, (start + n) / 16000],
                human_roles=sorted(set(roles)),
                observed_word_candidates=len(phrase),
                anchors=[kept[j] for j in sorted(kept)],
            ),
        )
        if i == 1 or i % 50 == 0 or i == 272:
            print(i, flush=True)


if __name__ == "__main__":
    main()
