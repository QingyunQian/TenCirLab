"""Static symbol reachability from reproduction computation code."""

import ast
from collections import defaultdict
from importlib.util import resolve_name


def import_bindings(tree, package):
    """Yield local name, bound path, imported path and containing module."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for item in node.names:
                top = item.name.split(".")[0]
                target = item.name if item.asname else top
                yield item.asname or top, target, item.name, item.name
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if node.level:
                module = resolve_name("." * node.level + module, package)
            for item in node.names:
                path = f"{module}.{item.name}"
                yield item.asname or item.name, path, path, module


def _dotted(node):
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        return [node.id, *reversed(parts)]
    return []


def _definition(path, definitions, exports):
    seen = set()
    while path.startswith("tencirlab.") and path not in seen:
        seen.add(path)
        prefix = path
        while prefix.startswith("tencirlab."):
            if prefix in definitions:
                return prefix
            if prefix in exports:
                path = exports[prefix] + path[len(prefix) :]
                break
            prefix = prefix.rpartition(".")[0]
        else:
            break
    return None


def _references(tree, scope, definitions, exports):
    found = set()
    for node in ast.walk(tree):
        if not isinstance(node, (ast.Name, ast.Attribute)) or not isinstance(
            node.ctx, ast.Load
        ):
            continue
        parts = _dotted(node)
        if not parts or parts[0] not in scope:
            continue
        path = ".".join([scope[parts[0]], *parts[1:]])
        symbol = _definition(path, definitions, exports)
        if symbol is not None:
            found.add(symbol)
    return found


def _component_graph(modules, code_lines):
    scopes, definitions, exports, line_sets = {}, {}, {}, {}
    for module, path in modules.items():
        if module == "tencirlab._reproduction_io":
            continue
        tree = ast.parse(path.read_text())
        package = module if path.name == "__init__.py" else module.rpartition(".")[0]
        scope = {name: target for name, target, _, _ in import_bindings(tree, package)}
        for name, target in scope.items():
            qualified = f"{module}.{name}"
            if qualified != target:
                exports[qualified] = target
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                name = f"{module}.{node.name}"
                scope[node.name] = name
                definitions[name] = node
        scopes[module] = scope
        line_sets[module] = code_lines(path)

    edges = {
        name: _references(node, scopes[name.rpartition(".")[0]], definitions, exports)
        for name, node in definitions.items()
    }
    return definitions, exports, line_sets, edges


def reuse_report(folders, modules, code_lines):
    """Return direct/shared symbol names and single-paper component LOC per folder."""
    definitions, exports, line_sets, edges = _component_graph(modules, code_lines)
    direct = {}
    direct_owners = defaultdict(set)
    owners = defaultdict(set)
    module_owners = defaultdict(set)
    for folder in folders:
        roots = set()
        for path in folder.glob("*.py"):
            if path.name in {"figures.py", "verify.py"}:
                continue
            tree = ast.parse(path.read_text())
            scope = {
                name: target
                for name, target, _, _ in import_bindings(tree, folder.name)
            }
            roots.update(_references(tree, scope, definitions, exports))
        direct[folder] = roots
        for name in roots:
            direct_owners[name].add(folder)
        pending = list(roots)
        while pending:
            name = pending.pop()
            if folder not in owners[name]:
                owners[name].add(folder)
                module_owners[name.rpartition(".")[0]].add(folder)
                pending.extend(edges[name])

    results = {}
    for folder in folders:
        shared = {
            name
            for name, papers in owners.items()
            if folder in papers
            and len(papers) > 1
            and not any(part.startswith("_") for part in name.split("."))
        }
        exclusive = sum(
            len(line_sets[m])
            for m, papers in module_owners.items()
            if papers == {folder}
        )
        for name, papers in owners.items():
            module = name.rpartition(".")[0]
            if papers == {folder} and len(module_owners[module]) > 1:
                node = definitions[name]
                first = min([node.lineno, *(d.lineno for d in node.decorator_list)])
                exclusive += len(
                    line_sets[module].intersection(range(first, node.end_lineno + 1))
                )
        directly_shared = {
            name
            for name in direct[folder]
            if name in shared and len(direct_owners[name]) > 1
        }
        results[folder] = (
            sorted(directly_shared),
            sorted(shared - directly_shared),
            exclusive,
        )
    return results
