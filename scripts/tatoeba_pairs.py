import argparse
import bz2
import json


def sentences(path):
    out = {}
    for line in bz2.open(path, "rt", encoding="utf-8"):
        sid, _, text = line.rstrip("\n").split("\t", 2)
        out[sid] = text
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--urdu", required=True, help="urd_sentences.tsv.bz2")
    parser.add_argument("--english", required=True, help="eng_sentences.tsv.bz2")
    parser.add_argument("--links", required=True, help="links.csv from links.tar.bz2")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    urdu, english = sentences(args.urdu), sentences(args.english)
    pairs = {}
    for line in open(args.links):
        a, b = line.split()
        if a in urdu and b in english and a not in pairs:
            pairs[a] = (english[b], urdu[a])
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(list(pairs.values()), f, ensure_ascii=False)
    print(len(pairs), "pairs")


if __name__ == "__main__":
    main()
