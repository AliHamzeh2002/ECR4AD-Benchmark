import argparse
from pathlib import Path

from ecr4ad.bmad import prepare_bmad


def main():
    parser = argparse.ArgumentParser(description="Locate, extract, or download Camelyon16-BMAD.")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    print(prepare_bmad(args.data_root, args.download))


if __name__ == "__main__":
    main()

