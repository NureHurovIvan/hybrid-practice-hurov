"""HYBRID (neuro-symbolic) pipeline:

    problem text --(LLM formalizer)--> IR --(validation)--> Z3 solver --(presentation)--> answer

Implemented components:
    1. FORMALIZER_PROMPT with general encoding guidelines and worked examples (not from any team set);
    2. validate_ir() checking schema, identifier names, integer domains, objective, and expression syntax via ir_solver.build();
    3. solve() with ONE retry passing validation feedback back to the model;
    4. run_solver() using limit=2 so "unique" and "multiple" can be told apart accurately;
    5. present() preserving solver status and objective deterministically while mapping variable values to the required answer format.

See docs/ir.md for the IR format.
"""
import ast
import json
import keyword
from typing import Any, Optional

from pydantic import BaseModel, Field

import ir_solver
import llm
from answer import Answer


class HybridError(Exception):
    """The hybrid pipeline could not produce an answer (recorded by run.py as an error, not as status "none")."""


class IRModel(BaseModel):
    """JSON schema the formalizer must follow. Keep it in sync with docs/ir.md."""
    variables: dict[str, Any]
    all_different: list[list[str]] = Field(default_factory=list)
    constraints: list[str] = Field(default_factory=list)
    objective: Optional[dict[str, str]] = None


# Compact IR description for the model. Consistent with ir_solver.py and docs/ir.md.
IR_SPEC = """IR format (JSON):
{
  "variables": {"<name>": [lo, hi]  or  {"values": [v1, v2, ...]}},     integer variables and their domains
  "all_different": [["<name>", ...], ...],                                 groups whose values must all differ
  "constraints": ["<expression>", ...],                                    every expression must be true
  "objective": {"maximize": "<expression>"}  or  {"minimize": "<expression>"}   ONLY for optimisation problems (otherwise omit or null)
}
Expressions may use: integer numbers, variable names, + - * // %, == != < <= > >=, and, or, not, abs(), parentheses.
Inside arithmetic a comparison counts as 1 (true) or 0 (false), e.g. "(A == 1) + (B == 1) == 1".
Only abs() is allowed as a function call. Do NOT use sum(), max(), min(), len(), floats, strings, or lists inside expressions.
Variable names must be valid identifiers: Latin letters, digits and underscores only, no spaces, cannot start with a digit."""

SYSTEM = (
    "You translate logic puzzles into a formal constraint representation (IR). "
    "Do not solve the puzzle. Answer only with a single valid JSON object matching the schema."
)

FORMALIZER_PROMPT = """Translate the puzzle below into the IR format. Do NOT solve the puzzle.

{ir_spec}

General modeling guidelines:
1. Choose clear integer variables (one per entity, letter, or item) with tight domains [lo, hi] or {{"values": [...]}}.
2. For distinctness ("different", "one per", "each stands for a different digit"), list all variables in "all_different".
3. Ordering and positions (1 = first/front, N = last/back):
   - "somewhere before / lower" -> A < B
   - "directly behind / immediately after" -> A == B + 1
   - "next to / adjacent" -> abs(A - B) == 1
   - "between A and B" -> (A < X and X < B) or (B < X and X < A)
   - "at either end" -> (A == 1) or (A == N)
4. Multi-day schedules with K slots per day (e.g., Mon..Wed with morning/afternoon -> K=2, slots 1..6):
   - day index (0-based): (X - 1) // K
   - morning slot (1-based odd slot when morning comes first): X % 2 == 1
   - afternoon slot (1-based even slot): X % 2 == 0
   - "same day": (A - 1) // K == (B - 1) // K
   - "day after": (A - 1) // K == (B - 1) // K + 1
   - "not on first day": (A - 1) // K != 0
   - Weekdays follow the standard order: Monday, Tuesday, Wednesday, Thursday, Friday, Saturday, Sunday.
5. Cryptarithms and digit puzzles:
   - One variable per unique letter with domain [0, 9] (or [1, 9] if zero is forbidden).
   - Leading letters of multi-digit numbers must be != 0.
   - Express column addition with positional weights, e.g. (100*A + 10*B + C) + (10*D + E) == 100*F + 10*G + H.
   - "even": (number_expr) % 2 == 0; "largest digit": L >= X for every other letter X.
6. Counting conditions:
   - "exactly K hold": (c1) + (c2) + ... == K
   - "at most K hold": (c1) + (c2) + ... <= K
7. Knights and knaves (truth-tellers=1, liars=0):
   - A statement S spoken by person X becomes "X == (S)".
8. Optimization:
   - Include "objective": {{"maximize": "<expr>"}} or {{"minimize": "<expr>"}} ONLY when the puzzle asks for the best/largest/smallest value.
   - Otherwise omit "objective" (do NOT include it for satisfaction puzzles).

Worked example 1 (ordering, satisfaction):
Puzzle: Three trains leave from platforms 1, 2 and 3: an intercity, a regional and an express, one per platform. The express does not leave from platform 1. The regional leaves from a platform with a lower number than the intercity. The intercity does not leave from platform 3.
JSON:
{{
  "variables": {{"Intercity": [1, 3], "Regional": [1, 3], "Express": [1, 3]}},
  "all_different": [["Intercity", "Regional", "Express"]],
  "constraints": ["Express != 1", "Regional < Intercity", "Intercity != 3"]
}}

Worked example 2 (budget selection, optimization):
Puzzle: Choose a subset of Tent (cost 4, value 7), Stove (cost 3, value 4), Camera (cost 5, value 6) within budget 8 to maximize total value.
JSON:
{{
  "variables": {{"Tent": [0, 1], "Stove": [0, 1], "Camera": [0, 1]}},
  "all_different": [],
  "constraints": ["4*Tent + 3*Stove + 5*Camera <= 8"],
  "objective": {{"maximize": "7*Tent + 4*Stove + 6*Camera"}}
}}

Now translate this puzzle into IR JSON:
Puzzle:
{text}
{feedback}"""


def formalize(problem: dict, feedback: Optional[str] = None) -> dict:
    """Ask the model for an IR encoding of the problem. `feedback` = error messages from a previous attempt."""
    fb = f"\nYour previous encoding was rejected:\n{feedback}\nFix these problems and output only valid JSON.\n" if feedback else ""
    prompt = FORMALIZER_PROMPT.format(ir_spec=IR_SPEC, text=problem["text"], feedback=fb)
    parsed, raw = llm.ask_json(prompt, IRModel, system=SYSTEM)
    return parsed.model_dump(exclude_none=True)


def _is_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def validate_ir(ir: dict) -> list[str]:
    """Return a list of human-readable error messages; an empty list means the IR is valid."""
    errors: list[str] = []

    if not isinstance(ir, dict):
        return ["IR must be a JSON object."]

    variables = ir.get("variables")
    if not isinstance(variables, dict) or not variables:
        errors.append("'variables' must be a non-empty object mapping variable names to domains.")
        return errors

    for name, dom in variables.items():
        if not isinstance(name, str) or not name.isidentifier() or keyword.iskeyword(name):
            errors.append(
                f"Invalid variable name '{name}': use only ASCII letters, digits and underscores, not starting with a digit or Python keyword."
            )
        if isinstance(dom, dict):
            if set(dom.keys()) != {"values"}:
                errors.append(f"Variable '{name}' dict domain must contain only the 'values' key.")
            else:
                vals = dom["values"]
                if not isinstance(vals, list) or not vals or not all(_is_int(v) for v in vals):
                    errors.append(f"Variable '{name}' 'values' domain must be a non-empty list of integers.")
        elif isinstance(dom, (list, tuple)):
            if len(dom) != 2 or not _is_int(dom[0]) or not _is_int(dom[1]):
                errors.append(f"Variable '{name}' range domain must be [lo, hi] with two integers.")
            elif dom[0] > dom[1]:
                errors.append(f"Variable '{name}' range domain [{dom[0]}, {dom[1]}] is empty (lo > hi).")
        else:
            errors.append(f"Variable '{name}' has invalid domain {dom!r}; expected [lo, hi] or {{\"values\": [...]}}.")

    all_diff = ir.get("all_different", [])
    if not isinstance(all_diff, list):
        errors.append("'all_different' must be a list of lists of variable names.")
    else:
        for i, grp in enumerate(all_diff):
            if not isinstance(grp, list) or not all(isinstance(g, str) for g in grp):
                errors.append(f"all_different[{i}] must be a list of variable name strings.")
                continue
            for g in grp:
                if g not in variables:
                    errors.append(f"all_different[{i}] references unknown variable '{g}'.")
            if len(grp) != len(set(grp)):
                errors.append(f"all_different[{i}] contains duplicate variable names.")

    constraints = ir.get("constraints", [])
    if not isinstance(constraints, list):
        errors.append("'constraints' must be a list of expression strings.")
    else:
        for i, c in enumerate(constraints):
            if not isinstance(c, str) or not c.strip():
                errors.append(f"constraints[{i}] must be a non-empty string.")

    objective = ir.get("objective")
    if objective is not None:
        if not isinstance(objective, dict) or len(objective) != 1:
            errors.append("'objective' must be an object with a single key: 'maximize' or 'minimize'.")
        else:
            (sense, expr), = objective.items()
            if sense not in ("maximize", "minimize"):
                errors.append(f"'objective' key must be 'maximize' or 'minimize', got '{sense}'.")
            if not isinstance(expr, str) or not expr.strip():
                errors.append(f"'objective.{sense}' must be a non-empty expression string.")

    if errors:
        return errors

    # Check every constraint and objective expression via ir_solver.build()
    try:
        zv, cons, conv = ir_solver.build(ir)
    except (ValueError, SyntaxError, TypeError, KeyError) as e:
        errors.append(f"Expression error in constraints: {e}")
        return errors

    if objective is not None:
        (sense, expr), = objective.items()
        try:
            conv(ast.parse(expr, mode="eval"))
        except (ValueError, SyntaxError, TypeError, KeyError) as e:
            errors.append(f"Expression error in objective '{expr}': {e}")

    return errors


def run_solver(ir: dict) -> dict:
    """Run Z3 on the IR. Uses limit=2 so 'unique' (1 solution) and 'multiple' (2+ solutions) can be distinguished."""
    return ir_solver.solve(ir, limit=2)


PRESENT_PROMPT = """A puzzle has been solved by a constraint solver. Rewrite the solver's result in the required JSON answer format.
Do NOT solve the puzzle again - only map the solver's assignment to the requested output format.

Return a JSON object with exactly these keys:
{{
  "status": "{status}",
  "solution": {{ ... }},
  "objective": {objective}
}}

Puzzle:
{text}

Encoding used by the solver:
{ir}

Solver assignment (variable -> value):
{assignment}

{answer_format}"""


def present(problem: dict, ir: dict, result: dict) -> dict:
    """Turn the solver result into the required answer format.

    Status and objective are always taken deterministically from the solver, never from the model.
    """
    status = result["status"]
    if status == "none":
        return Answer(status="none").model_dump()
    prompt = PRESENT_PROMPT.format(
        status=status,
        objective=json.dumps(result.get("objective")),
        text=problem["text"],
        ir=json.dumps(ir, ensure_ascii=False),
        assignment=json.dumps(result["solutions"][0], ensure_ascii=False),
        answer_format=problem["answer_format"],
    )
    parsed, raw = llm.ask_json(prompt, Answer, system="You format solver assignments into JSON. Answer only with JSON.")
    return Answer(status=status, solution=parsed.solution, objective=result.get("objective")).model_dump()


def solve(problem: dict) -> dict:
    """Returns {"answer": <Answer as dict>, "trace": {...}}. Raise HybridError if no answer can be produced."""
    trace: dict[str, Any] = {"attempts": []}

    ir: Optional[dict] = None
    errors: list[str] = []

    try:
        ir = formalize(problem)
        errors = validate_ir(ir)
    except llm.LLMError as e:
        errors = [f"JSON schema error: {e}"]
    trace["attempts"].append({"ir": ir, "errors": errors})

    # ONE retry with feedback if the first encoding failed schema validation or IR validation
    if errors:
        feedback = "\n".join(errors)
        ir = None
        try:
            ir = formalize(problem, feedback=feedback)
            errors = validate_ir(ir)
        except llm.LLMError as e:
            errors = [f"JSON schema error: {e}"]
        trace["attempts"].append({"ir": ir, "errors": errors})

    if errors or ir is None:
        raise HybridError("invalid IR: " + "; ".join(errors))

    try:
        result = run_solver(ir)
    except ValueError as e:
        raise HybridError(f"solver rejected the IR: {e}") from e

    trace["solver"] = {
        "status": result["status"],
        "n_solutions": len(result["solutions"]),
        "objective": result.get("objective"),
        "first_solution": result["solutions"][0] if result["solutions"] else None,
    }

    answer = present(problem, ir, result)
    return {"answer": answer, "trace": trace}
