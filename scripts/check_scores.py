"""Recalculate the paired corpus WERs from published or freshly generated counts."""

import argparse
import csv
from pathlib import Path


def rows(directory, filename):
    with (directory / filename).open(newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "directory",
        type=Path,
        nargs="?",
        default=Path(__file__).resolve().parents[1] / "published",
    )
    directory = parser.parse_args().directory
    asr = rows(directory, "Transcription-by-visit.csv")
    medical = rows(directory, "Medical-terms-by-visit.csv")
    visits = {row["visit"] for row in asr}
    if len(asr) != 57 or len(visits) != 57:
        raise ValueError("Expected one ASR score per PriMock57 visit.")
    for model in ("cohere", "medasr"):
        count = sum(int(row["reference_words"]) for row in asr)
        errors = sum(
            int(row[f"{model}_{kind}"])
            for row in asr
            for kind in ("sub", "ins", "dele")
        )
        print(f"{model}: overall {errors}/{count} ({errors / count:.1%})")
        for scope in ("Medical words", "Named medicines"):
            subset = [r for r in medical if r["scope"] == scope and r["model"] == model]
            if len(subset) != len(visits) or {r["visit"] for r in subset} != visits:
                raise ValueError(f"Incomplete {scope} scores for {model}")
            errors = sum(int(r["errors"]) for r in subset)
            count = sum(int(r["reference_mentions"]) for r in subset)
            print(f"  {scope}: {errors}/{count} ({errors / count:.1%})")
    wins = sum(float(r["cohere_wer"]) < float(r["medasr_wer"]) for r in asr)
    print(f"Cohere had lower overall WER on {wins}/{len(visits)} visits.")


if __name__ == "__main__":
    main()
