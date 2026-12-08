import re, unicodedata
import numpy as np
import jiwer
from scipy.optimize import linear_sum_assignment
from corpus import reference, read


def tokens(text):
    text = unicodedata.normalize("NFKC", text).casefold().replace("’", "'")
    # Dataset-specific annotation tags contain no words; preserve quoted uncertain words.
    text = re.sub(r"<[^>]*>", " ", text)
    text = re.sub(r"(?<=\w)'(?=\w)", "", text)
    return " ".join(re.findall(r"[^\W_]+", text, flags=re.UNICODE))


def der(ref, hyp, mask):
    r = ref[mask]
    h = hyp[mask]
    common = r.astype(np.int32).T @ h.astype(np.int32)
    ri, hi = linear_sum_assignment(-common)
    good = int(common[ri, hi].sum())
    nr = r.sum(axis=1)
    nh = h.sum(axis=1)
    return dict(
        ref=int(nr.sum()),
        miss=int(np.maximum(nr - nh, 0).sum()),
        fa=int(np.maximum(nh - nr, 0).sum()),
        conf=int(np.minimum(nr, nh).sum()) - good,
    )


def row_for_visit(key):
    a = read(key, "asr")
    d = read(key, "diar")
    turns = reference(key)
    reftext = " ".join(t[3] for t in turns)
    hyptext = " ".join(t[2] for t in a["result"])
    rr = jiwer.process_words(tokens(reftext), tokens(hyptext))
    frames = int(np.ceil(a["audio_s"] * 100))
    ref = np.zeros((frames, 2), bool)
    hyp = np.zeros((frames, 8), bool)
    collar = np.ones(frames, bool)
    for l, r, role, _ in turns:
        i, j = round(l * 100), round(r * 100)
        ref[i:j, int(role == "patient")] = True
        for b in (i, j):
            collar[max(0, b - 25) : min(frames, b + 25)] = False
    for s in d["result"]:
        hyp[round(s["Start"] * 100) : round(s["End"] * 100), int(s["Speaker"])] = True
    raw = der(ref, hyp, np.ones(frames, bool))
    relaxed = der(ref, hyp, collar)
    return dict(
        visit=key,
        audio_s=a["audio_s"],
        asr_s=a["inference_s"],
        diar_s=d["inference_s"],
        reference_words=rr.hits + rr.substitutions + rr.deletions,
        sub=rr.substitutions,
        ins=rr.insertions,
        dele=rr.deletions,
        wer=rr.wer,
        strict_der=raw,
        collar_der=relaxed,
        speakers=int(hyp.any(axis=0).sum()),
    )


def labelled_transcript(key, asr_component="asr"):
    a = read(key, asr_component)
    d = read(key, "diar")
    n = int(np.ceil(a["audio_s"] * 100)) + 1
    mask = np.zeros((n, 8), bool)
    for seg in d["result"]:
        mask[
            round(seg["Start"] * 100) : round(seg["End"] * 100), int(seg["Speaker"])
        ] = True
    result = []
    scores = mask.cumsum(axis=0, dtype=np.int32)
    scores = np.vstack((np.zeros(8, dtype=np.int32), scores))
    for t, end, word in a["result"]:
        lo = min(n - 1, max(0, round(t * 100)))
        hi = min(n, max(lo + 1, round(end * 100)))
        counts = scores[hi] - scores[lo]
        if counts.max() == 0:
            counts = scores[min(n, hi + 20)] - scores[max(0, lo - 20)]
        if counts.max() == 0:
            speaker = "?"
        else:
            ids = np.flatnonzero(counts >= max(1, counts.max() * 0.8))
            speaker = "+".join(str(i + 1) for i in ids)
        if not result or result[-1][0] != speaker:
            result.append((speaker, []))
        result[-1][1].append(word)
    return "\n".join(f"Speaker {s}: " + " ".join(words) for s, words in result)
