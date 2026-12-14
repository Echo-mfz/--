"""Dependency-free static checks. Does not import project code or execute tests."""
from __future__ import annotations
import ast
import builtins
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sys
import symtable


def main():
    root = Path(__file__).resolve().parents[1]
    paths = sorted([*root.joinpath("src").glob("*.py"), *root.joinpath("scripts").glob("*.py"),
                    *root.joinpath("tests").glob("*.py")])
    errors, trees, hashes = [], {}, {}
    for path in paths:
        relative = path.relative_to(root).as_posix()
        source = path.read_text(encoding="utf-8-sig")
        hashes[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
        try:
            trees[relative] = ast.parse(source, filename=relative)
            compile(source, relative, "exec")  # Compile in memory only; never execute.
            symbols = symtable.symtable(source, relative, "exec")
            declared = {s.get_name() for s in symbols.get_symbols() if s.is_assigned() or s.is_imported() or s.is_namespace()}
            allowed = set(dir(builtins)) | declared | {"__file__", "__name__", "__package__", "__doc__", "__annotations__"}
            def inspect_symbols(table):
                for symbol in table.get_symbols():
                    if symbol.is_referenced() and symbol.is_global() and symbol.get_name() not in allowed:
                        errors.append({"file": relative, "scope": table.get_name(), "reason": f"Unresolved global declaration: {symbol.get_name()}"})
                for child_table in table.get_children():
                    inspect_symbols(child_table)
            inspect_symbols(symbols)
        except SyntaxError as exc:
            errors.append({"file": relative, "line": exc.lineno, "reason": exc.msg})
    for relative, tree in trees.items():
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith(("src.", "scripts.")):
                target = node.module.replace(".", "/") + ".py"
                if target not in trees:
                    errors.append({"file": relative, "line": node.lineno, "reason": f"Missing local module: {target}"})
                    continue
                definitions = set()
                for child in trees[target].body:
                    if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                        definitions.add(child.name)
                    elif isinstance(child, ast.Assign):
                        definitions.update(n.id for n in child.targets if isinstance(n, ast.Name))
                    elif isinstance(child, (ast.Import, ast.ImportFrom)):
                        definitions.update(alias.asname or alias.name.split(".")[0] for alias in child.names)
                for alias in node.names:
                    if alias.name != "*" and alias.name not in definitions:
                        errors.append({"file": relative, "line": node.lineno, "reason": f"Missing imported local symbol: {node.module}.{alias.name}"})
        flags, accessed = set(), set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "add_argument":
                declared = [a.value for a in node.args if isinstance(a, ast.Constant) and isinstance(a.value, str)]
                dest = next((kw.value.value for kw in node.keywords if kw.arg == "dest" and isinstance(kw.value, ast.Constant)), None)
                if declared:
                    flags.add(dest or declared[0].lstrip("-").replace("-", "_"))
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "add_subparsers":
                flags.update(kw.value.value for kw in node.keywords if kw.arg == "dest" and
                             isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str))
            if isinstance(node, ast.For) and isinstance(node.target, ast.Name) and isinstance(node.iter, (ast.Tuple, ast.List)):
                values = [v.value for v in node.iter.elts if isinstance(v, ast.Constant) and isinstance(v.value, str)]
                for child in ast.walk(node):
                    if (isinstance(child, ast.Call) and isinstance(child.func, ast.Attribute) and
                            child.func.attr == "add_argument" and child.args and isinstance(child.args[0], ast.BinOp) and
                            isinstance(child.args[0].op, ast.Add) and isinstance(child.args[0].left, ast.Constant) and
                            child.args[0].left.value == "--" and isinstance(child.args[0].right, ast.Name) and
                            child.args[0].right.id == node.target.id):
                        flags.update(v.replace("-", "_") for v in values)
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "args":
                accessed.add(node.attr)
        if flags:
            for name in accessed - flags:
                errors.append({"file": relative, "reason": f"CLI attribute without declaration: {name}"})
    requirements = root / "requirements.txt"
    for line in requirements.read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.startswith("#") and not re.fullmatch(r"[A-Za-z0-9_-]+(?:==|>=)[0-9.]+", line):
            errors.append({"file": "requirements.txt", "reason": "Malformed requirement line"})
    # JSON parsing is a static format check, not dataset validation or an experiment.
    data_files = []
    for path in root.joinpath("data").glob("*.json"):
        try:
            json.loads(path.read_text(encoding="utf-8"))
            data_files.append(path.relative_to(root).as_posix())
        except ValueError as exc:
            errors.append({"file": str(path), "reason": str(exc)})
    report = {"checked_at_utc": datetime.now(timezone.utc).isoformat(), "python": sys.version,
              "scope": "AST + in-memory compile + symbol-table global declarations + local import declarations + CLI declarations + requirements syntax + JSON syntax",
              "project_imports_executed": False, "tests_executed": False, "models_loaded": False,
              "gpu_checked": False, "packages_installed": False,
              "python_files_checked": len(paths),
              "test_function_definitions": sum(isinstance(n, ast.FunctionDef) and n.name.startswith("test_")
                                                 for path, tree in trees.items() if path.startswith("tests/") for n in ast.walk(tree)),
              "data_json_syntax_checked": data_files, "errors": errors, "source_sha256": hashes}
    for path in [root / "configs/model.yaml", requirements, root / "pytest.ini"]:
        report["source_sha256"][path.relative_to(root).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    out = root / "reports"
    out.mkdir(exist_ok=True)
    (out / "static_check.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "source_sha256"}, ensure_ascii=False, indent=2))
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
