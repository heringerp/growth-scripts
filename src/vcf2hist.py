#!/usr/bin/env python3

import argparse
import logging
import sys
import gzip
from collections import Counter, defaultdict


def parse_variant(line):
    fields = line.split("\t")
    result = {"chrom": fields[0], "pos": fields[1], "id": fields[2]}
    samples = fields[9:]
    counter = Counter()
    no_haplotypes = 0
    for sample in samples:
        haplotypes = sample.split('|')
        no_haplotypes += len(haplotypes)
        counter.update(haplotypes)
    del counter['.']
    del counter['0']
    result["counter"] = counter
    return result, no_haplotypes


def main():
    logging.basicConfig(level=logging.DEBUG)
    parser = argparse.ArgumentParser(description='Converts a VCF file to a histogram for use in panacus')
    parser.add_argument('filename')

    args = parser.parse_args()
    logging.info(f"Converting {args.filename}")
    no_lines = 0
    no_haplotypes = -1

    cli_call = " ".join(sys.argv)
    allele_counts = defaultdict(int)
    opener = gzip.open if args.filename.endswith('.gz') else open
    with opener(args.filename, 'rt') as variants_file:
        for line in variants_file:
            line = line.strip()

            # Skip comments
            if line.startswith('#'):
                continue

            variant, curr_no_haplotypes = parse_variant(line)
            if no_haplotypes == -1:
                no_haplotypes = curr_no_haplotypes + 1
            for key, value in variant["counter"].items():
                if key.isdigit():
                    allele = int(key)
                    allele_value = value
                    # Include reference sequence
                    allele_counts[allele_value] += 1
            no_lines += 1
    allele_counts_list = list(sorted(allele_counts.items()))
    max_count = allele_counts_list[-1][0]

    logging.info(f"Parsed {no_lines} lines")

    print(f"# {cli_call}")
    print("panacus\thist")
    print("count\tallele")
    for i in range(0, max_count + 1):
        print(f"{i}\t{allele_counts[i]}")
    for i in range(max_count + 1, no_haplotypes + 1):
        print(f"{i}\t0")


if __name__ == '__main__':
    main()
