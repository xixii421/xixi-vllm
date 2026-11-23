"""Count runtime source, optionally comparing an explicit baseline directory."""

import argparse
import ast
import difflib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def lines(path):
    if not path.exists():
        return []
    source = path.read_text().splitlines()
    ignored = set()
    for node in ast.walk(ast.parse("\n".join(source))):
        if (
            isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
            and node.body
        ):
            first = node.body[0]
            if (
                isinstance(first, ast.Expr)
                and isinstance(first.value, ast.Constant)
                and isinstance(first.value.value, str)
            ):
                ignored.update(range(first.lineno, first.end_lineno + 1))
    return [
        line
        for index, line in enumerate(source, 1)
        if index not in ignored and line.strip() and not line.lstrip().startswith("#")
    ]


def runtime(root):
    if not (root / "src").is_dir():
        raise ValueError(f"Not an engine source directory (missing src/): {root}")
    paths = [*root.glob("*.py"), *(root / "src").rglob("*.py")]
    return {str(path.relative_to(root)): lines(path) for path in paths if path.name != "smoke.py"}


def measure(base, target):
    before, after = runtime(base), runtime(target)
    additions = deletions = 0
    for name in sorted(set(before) | set(after)):
        left, right = before.get(name, []), after.get(name, [])
        for kind, start, end, new_start, new_end in difflib.SequenceMatcher(
            None, left, right, autojunk=False
        ).get_opcodes():
            if kind != "equal":
                additions += new_end - new_start
                deletions += end - start
    return {
        "scope": "src plus production Python entry points; tests, bench, docs and smoke excluded",
        "baseline_effective": sum(map(len, before.values())),
        "target_effective": sum(map(len, after.values())),
        "added_effective": additions,
        "deleted_effective": deletions,
        "net_effective": additions - deletions,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, help="Optional baseline engine root, e.g. upstream V3")
    parser.add_argument("--limit", type=int, help="Maximum added effective lines; requires --base")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.limit is not None and args.base is None:
        parser.error("--limit requires --base")
    try:
        result = measure(args.base, ROOT) if args.base is not None else {
            "scope": "src plus production Python entry points; tests, bench, docs and smoke excluded",
            "target_effective": sum(map(len, runtime(ROOT).values())),
        }
    except ValueError as error:
        parser.error(str(error))
    if args.limit is not None and result["added_effective"] > args.limit:
        parser.error(f"runtime additions exceed {args.limit} effective lines")
    output = json.dumps(result, indent=2) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(output)
    print(output, end="")


if __name__ == "__main__":
    main()
