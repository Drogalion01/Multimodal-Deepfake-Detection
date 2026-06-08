import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Find apply_audio_augmentations occurrences in a notebook")
    parser.add_argument("notebook", type=str, help="Path to the .ipynb notebook file")
    args = parser.parse_args()

    p = Path(args.notebook)
    if not p.exists():
        raise FileNotFoundError(f"Notebook not found: {p}")
    nb = json.loads(p.read_text(encoding='utf-8'))
    for i, c in enumerate(nb.get('cells', []), 1):
        src = ''.join(c.get('source', []))
        if 'apply_audio_augmentations' in src:
            print('---')
            print('cell_index=', i)
            print('cell_type=', c.get('cell_type'))
            print('cell_id=', c.get('metadata', {}).get('id', '<no-id>'))
            for ln in src.splitlines():
                if 'apply_audio_augmentations' in ln:
                    print('    ', ln)
            print('\n')


if __name__ == "__main__":
    main()
