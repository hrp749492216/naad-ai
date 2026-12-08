"""Score a fixed, reference-derived vocabulary on the completed paired ASR run."""

import csv
from collections import Counter, defaultdict
from rapidfuzz.distance import Levenshtein
from corpus import REFERENCE, RUN, IDS, read, reference
from scoring import tokens

OUT = RUN / "results"
models = ("cohere", "medasr")
scopes = {
    "Medical words": {"medicine", "clinical word"},
    "Named medicines": {"medicine"},
    "Clinical words": {"clinical word"},
    "Clinical phrases": {"clinical phrase"},
    "All terms including phrases": {"medicine", "clinical word", "clinical phrase"},
}


def load_vocabulary():
    by_scope = {}
    with (REFERENCE / "medical-vocabulary.tsv").open() as f:
        entries = list(csv.DictReader(f, delimiter="\t"))
    for scope, categories in scopes.items():
        forms = {}
        for entry in entries:
            if entry["category"] not in categories:
                continue
            term = entry["term"]
            for alias in [term, *entry["accepted_alternatives"].split("|")]:
                if alias:
                    words = tuple(tokens(alias).split())
                    assert forms.get(words, term) == term
                    forms[words] = term
        by_scope[scope] = (forms, max(map(len, forms)))
    return by_scope


def mark(words, forms, max_length):
    full = []
    idx = 0
    while idx < len(words):
        for n in range(min(max_length, len(words) - idx), 0, -1):
            term = forms.get(tuple(words[idx : idx + n]))
            if term:
                full.append("@" + term)
                idx += n
                break
        else:
            full.append(words[idx])
            idx += 1
    return full


def write_csv(name, rows):
    with (OUT / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def run():
    vocab = load_vocabulary()
    summary = defaultdict(Counter)
    per_term = defaultdict(Counter)
    visits = []
    for visit in IDS:
        gold = tokens(" ".join(x[3] for x in reference(visit))).split()
        texts = {
            "cohere": tokens(read(visit, "cohere")["text"]).split(),
            "medasr": tokens(
                " ".join(x[2] for x in read(visit, "asr")["result"])
            ).split(),
        }
        for scope, params in vocab.items():
            ref = mark(gold, *params)
            terms = [s for s in ref if s.startswith("@")]
            for model, words in texts.items():
                hyp = mark(words, *params)
                predicted = [s for s in hyp if s.startswith("@")]
                edits = Counter(e.tag for e in Levenshtein.editops(terms, predicted))
                contextual_hits = Counter()
                for tag, start, end, _, _ in Levenshtein.opcodes(ref, hyp):
                    if tag == "equal":
                        contextual_hits.update(
                            t for t in ref[start:end] if t.startswith("@")
                        )
                for t, mentions in Counter(terms).items():
                    per_term[scope, t, model].update(
                        reference_mentions=mentions, context_matches=contextual_hits[t]
                    )
                assert len(terms) - edits["delete"] + edits["insert"] == len(predicted)
                counts = dict(
                    reference_mentions=len(terms),
                    predicted_mentions=len(predicted),
                    substitutions=edits["replace"],
                    deletions=edits["delete"],
                    insertions=edits["insert"],
                    errors=sum(edits.values()),
                    context_matches=sum(contextual_hits.values()),
                )
                summary[scope, model].update(counts)
                visits.append(dict(visit=visit, scope=scope, model=model, **counts))
    write_csv("Medical-terms-by-visit.csv", visits)
    details = [
        dict(scope=scope, term=t[1:], model=model, **counts)
        for (scope, t, model), counts in sorted(per_term.items())
    ]
    write_csv("Medical-terms-by-term.csv", details)
    for scope in scopes:
        rows = [r for r in visits if r["scope"] == scope]
        paired = [
            (a, b) for a, b in zip(rows[::2], rows[1::2]) if a["reference_mentions"]
        ]
        print(
            scope,
            "covered visits",
            len(paired),
            "W/T/L",
            [
                sum(
                    (a["errors"] > b["errors"]) - (a["errors"] < b["errors"]) == v
                    for a, b in paired
                )
                for v in (-1, 0, 1)
            ],
        )
        for model in models:
            counts = summary[scope, model]
            print(
                model,
                dict(counts),
                f"{counts['errors'] / counts['reference_mentions']:.3%}",
            )
    return summary, visits, details


if __name__ == "__main__":
    run()
