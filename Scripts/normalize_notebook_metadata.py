import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Normalize notebook cell metadata by adding missing 'language' fields")
    parser.add_argument("notebook", type=str, help="Path to the .ipynb notebook file")
    args = parser.parse_args()

    p = Path(args.notebook)
    if not p.exists():
        raise FileNotFoundError(f"Notebook not found: {p}")
    nb = json.loads(p.read_text(encoding='utf-8'))
    changed = 0
    for c in nb.get('cells', []):
        meta = c.setdefault('metadata', {})
        if 'language' not in meta:
            meta['language'] = ('python' if c.get('cell_type') == 'code' else 'markdown')
            changed += 1
    p.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding='utf-8')
    print('cells_updated=', changed)


if __name__ == "__main__":
    main()
