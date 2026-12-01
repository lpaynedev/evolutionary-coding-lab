"""A deliberately tiny Python-shaped evaluator for a synthetic fixture, not a sandbox."""
from __future__ import annotations

import ast
import math
import operator
import re
from dataclasses import dataclass

_MAX_SOURCE = 8_000
_MAX_AST = 750
_MAX_DEPTH = 40
_MAX_STEPS = 50_000
_MAX_ITEMS = 256
_MAX_CASES = 64
_MAX_TEXT = 4_096
_MAX_TREE = 4_096
_MAX_NUMBER = 10**12

_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_]{0,47}\Z")
_NUMERIC = (int, float, bool)
_ATOM = (*_NUMERIC, str, type(None))
_BUILTINS = {"abs", "len", "max", "min", "range", "sorted", "sum"}
_METHODS = {"get", "lower", "split", "strip"}
WORD_COUNT_CALLS = ("str.lower", "dict.get")
_DIAGNOSTIC_CALLS = frozenset({"append", "extend", "replace", "join", "isalnum", "isalpha",
                               "isascii", "enumerate", "zip", "ord", "chr", "list", "dict",
                               "set", "tuple", "print", "open", "exec", "eval", "findall", "sub"})
assert {call.split(".")[1] for call in WORD_COUNT_CALLS} <= _METHODS
_MATH = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod,
}
_RELATIONS = {
    ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt, ast.LtE: operator.le,
    ast.Gt: operator.gt, ast.GtE: operator.ge,
}
_ALLOWED = {
    ast.Module, ast.FunctionDef, ast.arguments, ast.arg, ast.Return, ast.Assign,
    ast.If, ast.For, ast.Constant, ast.Name, ast.List, ast.Tuple, ast.Dict,
    ast.Load, ast.Store, ast.Subscript, ast.BinOp, ast.UnaryOp, ast.Compare,
    ast.BoolOp, ast.IfExp, ast.Call, ast.Attribute, ast.ListComp, ast.GeneratorExp,
    ast.comprehension, ast.And, ast.Or, ast.Not, ast.UAdd, ast.USub, ast.In, ast.NotIn,
    *_MATH, *_RELATIONS,
}


class CandidateError(ValueError):
    """A bounded rejection; messages omit input data and Python tracebacks."""


def _name(value):
    return _NAME.fullmatch(value) and "__" not in value


def _check_scalar(value):
    kind = type(value)
    if kind is str:
        if len(value) > _MAX_TEXT:
            raise CandidateError("text length limit exceeded")
    elif kind in (int, float):
        if abs(value) > _MAX_NUMBER or not math.isfinite(value):
            raise CandidateError("numeric limit exceeded")
    elif kind is not bool and value is not None:
        raise CandidateError("unsupported scalar")
    return value


def _json_tree(value):
    """Validate and copy bounded data, without consulting object protocols."""
    nodes = _MAX_TREE
    text = _MAX_TEXT * 4

    def visit(item, depth):
        nonlocal nodes, text
        nodes -= 1
        if nodes < 0 or depth > 12:
            raise CandidateError("data size or depth limit exceeded")
        kind = type(item)
        if kind in (list, tuple):
            if len(item) > _MAX_ITEMS:
                raise CandidateError("sequence length limit exceeded")
            return [visit(x, depth + 1) for x in item]
        if kind is dict:
            if len(item) > _MAX_ITEMS or any(type(key) is not str for key in item):
                raise CandidateError("expected a bounded dictionary with text keys")
            return {visit(k, depth + 1): visit(v, depth + 1) for k, v in item.items()}
        if kind is str:
            text -= len(item)
            if text < 0:
                raise CandidateError("data text limit exceeded")
        return _check_scalar(item)

    return visit(value, 0)


def _reject(node, message):
    line = getattr(node, "lineno", None)
    suffix = f" at line {line}" if line is not None else ""
    raise CandidateError(message + suffix)


def _bare_signature(fn, name, parameters):
    args = fn.args
    bare = (not args.posonlyargs and not args.kwonlyargs and not args.defaults
            and not args.vararg and not args.kwarg and not fn.decorator_list
            and not getattr(fn, "type_params", ()) and fn.returns is None
            and all(arg.annotation is None for arg in args.args))
    if not bare or fn.name != name or tuple(arg.arg for arg in args.args) != parameters:
        _reject(fn, "candidate signature does not match the fixture")


def _validate(tree):
    allowed_attributes = set()
    pending = [(tree, 0)]
    seen = 0
    while pending:
        node, depth = pending.pop()
        seen += 1
        if seen > _MAX_AST or depth > _MAX_DEPTH:
            _reject(node, "syntax size or depth limit exceeded")
        if type(node) not in _ALLOWED:
            _reject(node, f"unsupported syntax: {type(node).__name__}")
        if isinstance(node, ast.FunctionDef) and node is not tree.body[0]:
            _reject(node, "nested functions are not supported")
        if isinstance(node, ast.Name):
            if not _name(node.id):
                _reject(node, "invalid identifier")
            if isinstance(node.ctx, ast.Store) and node.id in _BUILTINS:
                _reject(node, "predefined names cannot be reassigned")
        if isinstance(node, ast.Constant):
            _check_scalar(node.value)
        if isinstance(node, ast.Assign):
            if len(node.targets) != 1 or not isinstance(node.targets[0], (ast.Name, ast.Subscript)):
                _reject(node, "expected one simple assignment target")
        if isinstance(node, (ast.For, ast.comprehension)):
            if not isinstance(node.target, ast.Name):
                _reject(node, "loop target must be a single name")
            if getattr(node, "is_async", False) or getattr(node, "orelse", ()):
                _reject(node, "async loops and loop else are not supported")
        if isinstance(node, (ast.ListComp, ast.GeneratorExp)) and len(node.generators) != 1:
            _reject(node, "comprehension requires exactly one for clause")
        if isinstance(node, ast.Dict) and None in node.keys:
            _reject(node, "unpacking is not supported")
        if isinstance(node, ast.Call):
            if node.keywords:
                _reject(node, "keyword arguments are not supported")
            if isinstance(node.func, ast.Name) and node.func.id in _BUILTINS:
                pass
            elif isinstance(node.func, ast.Attribute) and node.func.attr in _METHODS:
                allowed_attributes.add(id(node.func))
            else:
                target = node.func
                name = target.attr if type(target) is ast.Attribute else target.id if type(target) is ast.Name else None
                detail = name if name in _DIAGNOSTIC_CALLS else type(target).__name__
                _reject(node, f"only predefined calls are supported: {detail}")
        if isinstance(node, ast.Attribute) and id(node) not in allowed_attributes:
            _reject(node, "attribute access is not supported")
        pending.extend((child, depth + 1) for child in ast.iter_child_nodes(node))


@dataclass(frozen=True)
class Candidate:
    _params: tuple[str, ...]
    _body: tuple[ast.stmt, ...]

    def run(self, *args):
        if len(args) != len(self._params):
            raise CandidateError("candidate argument count does not match fixture")
        env = dict(zip(self._params, _json_tree(args)))
        try:
            _Machine().block(self._body, env)
        except _Returned as outcome:
            return _json_tree(outcome.value)
        except CandidateError:
            raise
        except (ArithmeticError, IndexError, KeyError, TypeError, ValueError) as cause:
            raise CandidateError(f"invalid operation: {type(cause).__name__}") from None
        raise CandidateError("candidate did not return a value")


def compile_candidate(source: str, name: str, parameters: tuple[str, ...]) -> Candidate:
    """Parse one exact fixture function. This never compiles or runs Python bytecode."""
    if type(source) is not str or len(source) > _MAX_SOURCE:
        raise CandidateError("candidate source size limit exceeded")
    try:
        byte_count = len(source.encode())
    except UnicodeError:
        raise CandidateError("invalid candidate source encoding") from None
    if byte_count > _MAX_SOURCE:
        raise CandidateError("candidate source size limit exceeded")
    try:
        tree = ast.parse(source, mode="exec")
    except SyntaxError as cause:
        raise CandidateError(f"invalid Python syntax at line {cause.lineno or 1}") from None
    except (RecursionError, UnicodeError, ValueError):
        raise CandidateError("invalid or oversized candidate source") from None
    if len(tree.body) != 1 or type(tree.body[0]) is not ast.FunctionDef:
        raise CandidateError("candidate must contain exactly one function")
    if (type(name) is not str or not _name(name) or type(parameters) is not tuple
            or not 1 <= len(parameters) <= 8 or any(
                type(arg) is not str or not _name(arg) or arg in _BUILTINS for arg in parameters
            ) or len(set(parameters)) != len(parameters)):
        raise CandidateError("invalid fixture signature")
    fn = tree.body[0]
    _bare_signature(fn, name, tuple(parameters))
    _validate(tree)
    return Candidate(tuple(parameters), tuple(fn.body))


def evaluate_cases(candidate: Candidate, cases) -> list[dict]:
    """Run fresh, isolated evaluation state per case; caller decides what to reveal."""
    if type(cases) not in (tuple, list) or len(cases) > _MAX_CASES:
        raise CandidateError("expected a bounded sequence of argument lists")
    results = []
    for args in cases:
        try:
            if type(args) not in (tuple, list):
                raise CandidateError("expected a case argument list")
            results.append({"ok": True, "value": candidate.run(*args)})
        except CandidateError as cause:
            results.append({"ok": False, "error": str(cause)})
    return results


class _Returned(Exception):
    def __init__(self, value):
        self.value = value


def _bounded_seq(items):
    if len(items) > _MAX_ITEMS:
        raise CandidateError("sequence length limit exceeded")
    return items


def _iterable(value):
    if type(value) in (list, tuple, str):
        return value
    raise CandidateError("loop expects a text or list value")


def _number(value):
    if type(value) not in _NUMERIC:
        raise CandidateError("expected a number")
    return value


def _compare(op, left, right):
    if isinstance(op, (ast.In, ast.NotIn)):
        if type(left) not in _ATOM or type(right) not in (str, list, tuple, dict):
            raise CandidateError("unsupported membership operands")
        match = left in right
        return not match if isinstance(op, ast.NotIn) else match
    if type(left) not in _ATOM or type(right) not in _ATOM:
        raise CandidateError("only scalar comparisons are supported")
    return _RELATIONS[type(op)](left, right)


class _Machine:
    def __init__(self):
        self.left = _MAX_STEPS

    def step(self):
        self.left -= 1
        if self.left < 0:
            raise CandidateError("candidate step budget exhausted")

    def block(self, body, env):
        for stmt in body:
            self.step()
            if isinstance(stmt, ast.Return):
                raise _Returned(self.value(stmt.value, env) if stmt.value else None)
            if isinstance(stmt, ast.Assign):
                value = self.value(stmt.value, env)
                target = stmt.targets[0]
                if isinstance(target, ast.Name):
                    env[target.id] = value
                else:
                    obj, key = self.value(target.value, env), self.value(target.slice, env)
                    if type(obj) is not dict or type(key) is not str or type(value) not in _ATOM:
                        _reject(stmt, "subscript assignment requires a text-key dictionary and scalar")
                    if key not in obj and len(obj) >= _MAX_ITEMS:
                        _reject(stmt, "dictionary size limit exceeded")
                    obj[key] = value
            elif isinstance(stmt, ast.If):
                self.block(stmt.body if self.value(stmt.test, env) else stmt.orelse, env)
            elif isinstance(stmt, ast.For):
                for item in _iterable(self.value(stmt.iter, env)):
                    self.step()
                    env[stmt.target.id] = item
                    self.block(stmt.body, env)
            else:
                _reject(stmt, "unsupported statement")

    def value(self, expr, env):
        self.step()
        if isinstance(expr, ast.Constant):
            return expr.value
        if isinstance(expr, ast.Name):
            if expr.id not in env:
                _reject(expr, "unknown variable")
            return env[expr.id]
        if isinstance(expr, (ast.List, ast.Tuple)):
            items = _bounded_seq([self.value(x, env) for x in expr.elts])
            return tuple(items) if isinstance(expr, ast.Tuple) else items
        if isinstance(expr, ast.Dict):
            keys = [self.value(k, env) for k in expr.keys]
            if any(type(k) is not str for k in keys) or len(keys) > _MAX_ITEMS:
                _reject(expr, "expected a bounded dictionary with text keys")
            return dict(zip(keys, (self.value(v, env) for v in expr.values)))
        if isinstance(expr, ast.Subscript):
            obj, key = self.value(expr.value, env), self.value(expr.slice, env)
            if ((type(obj) in (list, tuple, str) and type(key) is int)
                    or (type(obj) is dict and type(key) is str)):
                return obj[key]
            _reject(expr, "unsupported indexing")
        if isinstance(expr, ast.BinOp):
            left, right = self.value(expr.left, env), self.value(expr.right, env)
            if isinstance(expr.op, ast.Add):
                if type(left) is str and type(right) is str:
                    return _check_scalar(left + right)
                if type(left) in (list, tuple) and type(right) is type(left):
                    return _bounded_seq(left + right)
            return _check_scalar(_MATH[type(expr.op)](_number(left), _number(right)))
        if isinstance(expr, ast.UnaryOp):
            operand = self.value(expr.operand, env)
            if isinstance(expr.op, ast.Not):
                return not operand
            return -_number(operand) if isinstance(expr.op, ast.USub) else +_number(operand)
        if isinstance(expr, ast.Compare):
            left = self.value(expr.left, env)
            for op, other in zip(expr.ops, expr.comparators):
                right = self.value(other, env)
                if not _compare(op, left, right):
                    return False
                left = right
            return True
        if isinstance(expr, ast.BoolOp):
            for part in expr.values:
                value = self.value(part, env)
                if bool(value) == isinstance(expr.op, ast.Or):
                    return value
            return value
        if isinstance(expr, ast.IfExp):
            return self.value(expr.body if self.value(expr.test, env) else expr.orelse, env)
        if isinstance(expr, (ast.ListComp, ast.GeneratorExp)):
            gen = expr.generators[0]
            local, out = env.copy(), []
            for item in _iterable(self.value(gen.iter, env)):
                self.step()
                local[gen.target.id] = item
                if all(self.value(f, local) for f in gen.ifs):
                    out.append(self.value(expr.elt, local))
                    _bounded_seq(out)
            return out
        if isinstance(expr, ast.Call):
            args = [self.value(a, env) for a in expr.args]
            if isinstance(expr.func, ast.Name):
                return self.call(expr.func.id, args)
            target = self.value(expr.func.value, env)
            return self.method(expr.func.attr, target, args)
        _reject(expr, "unsupported expression")

    @staticmethod
    def call(name, args):
        if name == "range" and 1 <= len(args) <= 3 and all(type(x) is int for x in args):
            items = range(*args)
            return list(_bounded_seq(items))
        if name == "abs" and len(args) == 1:
            return abs(_number(args[0]))
        if name == "len" and len(args) == 1 and type(args[0]) in (str, tuple, list, dict):
            return len(args[0])
        if name in ("sum", "sorted") and len(args) == 1 and type(args[0]) in (list, tuple):
            items = [_number(x) for x in args[0]]
            return _check_scalar(sum(items)) if name == "sum" else sorted(items)
        if name in ("min", "max") and args:
            items = args[0] if len(args) == 1 and type(args[0]) in (list, tuple) else args
            return (min if name == "min" else max)(_number(x) for x in items)
        raise CandidateError("invalid arguments for predefined call")

    @staticmethod
    def method(name, target, args):
        if name == "get" and type(target) is dict and 1 <= len(args) <= 2 and type(args[0]) is str:
            return target.get(*args)
        if type(target) is str:
            if name == "lower" and not args:
                return _check_scalar(target.lower())
            if len(args) <= 1 and (not args or type(args[0]) is str):
                if name == "split":
                    return _bounded_seq(target.split(*args))
                if name == "strip":
                    return target.strip(*args)
        raise CandidateError("invalid arguments for predefined method")
