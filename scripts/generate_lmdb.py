#!/usr/bin/env python
"""Build the LMDB database from a directory of processed pocket data.

The output path is derived from the source directory, so a source of
``data/crossdocked_v1.1_pocket10`` produces
``data/crossdocked_v1.1_pocket10_processed.lmdb`` beside it, together with the
matching ``_name2id.pt`` index.

    python scripts/generate_lmdb.py --source data/crossdocked_v1.1_pocket10
"""
import argparse
import sys

from gemini_mol.data.dataset import ProteinLigandDataset


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument('--source', required=True,
                        help='directory of extracted pockets, holding index.pkl')
    parser.add_argument('--validate', action='store_true',
                        help='run the protein and ligand validators while building')
    args = parser.parse_args()

    print(f"Creating LMDB from: {args.source}")
    try:
        dataset = ProteinLigandDataset(
            raw_path=args.source,
            config=None,
            transform=None,
            validate=args.validate,
        )
    except FileNotFoundError as e:
        sys.exit(f"{e}\nRun the pocket extraction step first.")

    print(f"Total samples: {len(dataset)}")
    print(f"LMDB path:     {dataset.processed_path}")
    print(f"Index path:    {dataset.name2id_path}")


if __name__ == '__main__':
    main()
