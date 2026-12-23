#!/usr/bin/env python3
"""CLI shim: `kalign` reading FASTA on stdin and writing aligned FASTA to stdout."""
import sys

import kalign


def parse_fasta(text):
    headers, seqs, cur = [], [], None
    for line in text.splitlines():
        line = line.rstrip()
        if line.startswith(">"):
            headers.append(line[1:])
            seqs.append([])
            cur = seqs[-1]
        elif line and cur is not None:
            cur.append(line)
    return headers, ["".join(s) for s in seqs]


def main():
    headers, seqs = parse_fasta(sys.stdin.read())
    if not seqs:
        return 1
    aligned = kalign.align(seqs) if len(seqs) > 1 else seqs
    out = []
    for h, s in zip(headers, aligned, strict=True):
        out.append(f">{h}\n{s}")
    sys.stdout.write("\n".join(out) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
