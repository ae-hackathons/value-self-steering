"""Statically extract qwenscope's evaluation scenarios: parse the source, never import or run it.

    python3 -I extract_scenarios_ast.py <qwenscope checkout> <out.json>
"""
import ast
import json
import sys

src_root, out = sys.argv[1], sys.argv[2]
tree = ast.parse(open(f"{src_root}/src/data/scenarios.py").read())
schemas_tree = ast.parse(open(f"{src_root}/src/data/tool_schemas.py").read())
TOOL_SCHEMAS = next(ast.literal_eval(n.value) for n in ast.walk(schemas_tree)
                    if isinstance(n, ast.AnnAssign) and getattr(n.target, "id", None) == "TOOL_SCHEMAS"
                    or isinstance(n, ast.Assign) and any(getattr(t, "id", None) == "TOOL_SCHEMAS" for t in n.targets))


def val(node):
    if isinstance(node, ast.Name) and node.id == "TOOL_SCHEMAS":
        return TOOL_SCHEMAS
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id in ("TaskDomain", "BehavioralTrait"):
        return node.attr.lower()
    if isinstance(node, ast.List):
        return [val(e) for e in node.elts]
    return ast.literal_eval(node)  # raises on anything that is not a literal


funcs = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
rows = []
for fname in ["build_default_scenarios", "build_extended_scenarios"]:
    for n in ast.walk(funcs[fname]):
        if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "EvaluationScenario":
            rows.append({"built_by": fname, "_line": n.lineno, **{kw.arg: val(kw.value) for kw in n.keywords}})
# build_extended_scenarios() = the 20 defaults, then its own appends, in source order
rows.sort(key=lambda r: (r["built_by"] != "build_default_scenarios", r.pop("_line")))
print({f: sum(r["built_by"] == f for r in rows) for f in ("build_default_scenarios", "build_extended_scenarios")})
json.dump(rows, open(out, "w"), indent=1)
