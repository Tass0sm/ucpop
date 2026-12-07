"""Partial-order planning with deferred threat resolution

A plan-space search like POP3's, except that threats are never flaws.
Instead, once a plan has no open goals, the conditions under which every
precondition holds are compiled into a formula over the plan's bindings and
the order of its steps:

    for each precondition q of each step c (and each goal):
        some establisher E (a step with an effect unifying with q under U_E)
        comes before c with U_E holding, and every clobberer t (a step with an
        effect unifying with not q under C_t) has C_t false or comes before E
        or after c.

This is exact for actions without conditional effects: a grounding and a
total order of the steps satisfying the formula is a valid execution, and
every valid execution of the plan satisfies it. So the plan, its bindings
and the formula together are the most general plan for its steps and links,
and whoever executes it may pick any grounding and order satisfying them.

A plan is complete when it has no open goals and the formula is satisfiable
(checked with z3). When it is not, the preconditions in an unsatisfiable
core get another establisher: a new step, since the existing ones already
take part in the formula. Search prefers fewer steps, then fewer orderings,
then fewer binding commitments: an ordering only removes executions, so
links that need none (e.g. to the initial state) are preferred. As in PCOP, a goal that several effects of one producer unify
with is linked under the disjunction of their unifiers.

Only actions without conditional or universally quantified effects, and
preconditions and goals that are conjunctions of literals and equalities,
are supported.
"""

import logging
from dataclasses import dataclass, replace
from enum import Enum
from functools import lru_cache

import z3
from frozendict import frozendict
from unified_planning.model import Effect, FNode, Problem

from ucpop.classes import PlanStep, POP3Plan as Plan
from ucpop.heuristic import AddHeuristic
from ucpop.pcop import DisjunctiveLinkNode, DisjunctiveLinking
from ucpop.pop3 import POP3, POP3SearchNode, _effect_sort_key
from ucpop.utils import effect_to_conjunct, initial_values_to_conjuncts
from ucpop.variable import Bindings, UniversalVar, Var, most_general_unification, to_symbol, unify_args

logger = logging.getLogger(__name__)


def _supported_goal(q: FNode) -> bool:
    if q.is_and():
        return all(_supported_goal(arg) for arg in q.args)
    if q.is_not():
        q = q.arg(0)
    return q.is_fluent_exp() or q.is_equals()


def check_supported(problem: Problem):
    """Raise ValueError if PROBLEM uses what the deferred planner does not
    support."""
    for action in problem.actions:
        for effect in action.effects:
            if effect.is_conditional() or effect.is_forall():
                raise ValueError(f"{action.name} has a conditional or universally quantified effect")
        if not all(_supported_goal(pc) for pc in action.preconditions):
            raise ValueError(f"{action.name} has a precondition other than a conjunction of literals and equalities")
    if not all(_supported_goal(g) for g in problem.goals):
        raise ValueError("a goal is not a conjunction of literals and equalities")


@dataclass(eq=True, frozen=True)
class Clobberer:
    step: int
    condition: frozenset    # the codesignations under which it clobbers


@dataclass(eq=True, frozen=True)
class Establisher:
    step: int
    condition: frozenset    # the codesignations under which it establishes
    clobberers: tuple[Clobberer, ...]


@dataclass(eq=True, frozen=True)
class Support:
    """Precondition CONDITION of step STEP holds when one of ESTABLISHERS
    comes before STEP under its condition, with none of its clobberers
    coming between them under theirs."""
    condition: FNode
    step: int
    establishers: tuple[Establisher, ...]


class _Order:
    """possibly_before/possibly_between of PLAN on step ids, as in BasePlan,
    with each step's descendants found once per plan instead of by a DFS per
    query."""

    def __init__(self, plan: Plan):
        self.adj = plan.adj_list
        self._reach = {}

    def reach(self, u: int) -> set:
        """U and every step after it."""
        r = self._reach.get(u)
        if r is None:
            r, stack = set(), [u]
            while stack:
                x = stack.pop()
                if x not in r:
                    r.add(x)
                    stack.extend(self.adj.get(x, ()))
            self._reach[u] = r
        return r

    def before(self, a: int, b: int) -> bool:
        """BasePlan.possibly_before(step a, step b)."""
        if a == b or a == -1 or b == 0:
            return False
        if a == 0 or b == -1:
            return True
        return b in self.adj and a not in self.reach(b)

    def after(self, a: int, b: int) -> bool:
        """BasePlan.possibly_after(step a, step b)."""
        if a == b or a == 0 or b == -1:
            return False
        if a == -1 or b == 0:
            return True
        return a in self.adj and b not in self.reach(a)


# step.action (or the start step's effects) -> (that object, its literals)
_LITERALS = {}


def _literals(step: PlanStep) -> tuple:
    """(positive, fluent, atom) for each effect of STEP, in _effect_sort_key
    order, the order compile_formula always visited them in. Cached per
    action, since all its steps have the same effects."""
    key = step.action if step.action is not None else step.effects
    hit = _LITERALS.get(id(key))
    if hit is not None and hit[0] is key:
        return hit[1]
    out = []
    for e in sorted(step.effects, key=_effect_sort_key):
        lit = effect_to_conjunct(e) if isinstance(e, Effect) else e
        positive = not lit.is_not()
        atom = lit if positive else lit.arg(0)
        if not atom.is_fluent_exp():
            raise ValueError(f"effect {e} of step {step.id} is not a literal")
        out.append((positive, atom.fluent(), atom))
    _LITERALS[id(key)] = (key, tuple(out))
    return _LITERALS[id(key)][1]


# (atom, step id) -> the atom's arguments as symbols (to_symbol)
_SYMBOLS = {}


def _symbols(atom: FNode, step_id: int) -> tuple | None:
    """ATOM's arguments as ucpop symbols for step STEP_ID, or None if one is
    a universally quantified variable (then unify_args does the work).
    Cached across plans: it depends on nothing else."""
    key = (atom, step_id)
    syms = _SYMBOLS.get(key, False)
    if syms is False:
        syms = tuple(to_symbol(a, step_id) for a in atom.args)
        if any(isinstance(x, UniversalVar) for x in syms):
            syms = None
        _SYMBOLS[key] = syms
    return syms


class _Views:
    """For each symbol, (root, constant, noncodesignations) under BINDINGS,
    as Bindings._get_repr finds them, looked up once per plan."""

    def __init__(self, bindings: Bindings):
        self.bindings = bindings
        self.nodes = bindings.nodes
        self.memo = {}

    def __call__(self, x):
        v = self.memo.get(x)
        if v is None:
            root = Bindings._find(self.nodes, x)
            node = self.nodes.get(root)
            if node is None:
                node = Bindings._make_node(x)
            v = self.memo[x] = (root, node.constant, node.noncodesignation)
        return v

    def unify(self, q: FNode, q_step_id: int, r: FNode, r_step_id: int):
        """unify_args(q.args, q_step_id, r.args, r_step_id, bindings) for
        atoms Q and R, with Bindings._can_unify on the cached views."""
        xs, ys = _symbols(q, q_step_id), _symbols(r, r_step_id)
        if xs is None or ys is None:
            return unify_args(q.args, q_step_id, r.args, r_step_id, self.bindings)
        result = []
        for x, y in zip(xs, ys):
            rx, cx, nx = self(x)
            ry, cy, ny = self(y)
            if rx == ry:
                continue
            if cx and cy and cx != cy:
                return None
            if rx in ny or ry in nx:
                return None
            result.append((x, y, True))
        return result


# Establishers from the same step whose clobberers are the same are merged
# into one, under the disjunction of their conditions, in the z3 encoding
# (_Encoding.support); the formula itself keeps one per unifier, since
# holds, show_plan and compile_orderings read each condition as a
# conjunction. The initial state gets one establisher per object (e.g.
# r = robot_k), each repeating the same clobberers, so the encoding grew
# about n^3 on n-robot pick-and-place.
def compile_formula(plan: Plan) -> tuple[Support, ...]:
    """The formula, one Support for each precondition of each step that has
    a link. Establishers that cannot come before the step, and clobberers that
    cannot come between, are left out.

    Same result as unifying the condition with every effect of every step
    (most_general_unification), but only effects of the condition's fluent
    are tried: effects are indexed by (polarity, fluent). A condition's
    clobbering effects don't depend on the establisher, so they are unified
    once per support, and orderings are looked up in _Order. Each
    variable's binding root is found once per plan (_Views)."""
    order = _Order(plan)
    views = _Views(plan.bindings)
    # (positive, fluent) -> [(step, atom)], by step id then effect order
    index = {}
    for s in sorted(plan.steps, key=lambda s: s.id):
        for positive, fluent, atom in _literals(s):
            index.setdefault((positive, fluent), []).append((s, atom))

    supports = []
    for q, c in sorted({(link.condition, link.step_c) for link in plan.links}, key=lambda p: (p[1].id, p[0].node_id)):
        positive = not q.is_not()
        atom = q if positive else q.arg(0)
        # the effects unifying with not q, and under what (any establisher)
        clobbering = [(t, k) for t, t_atom in index.get((not positive, atom.fluent()), ())
                      if t.id not in (c.id, 0, -1) and (k := views.unify(atom, c.id, t_atom, t.id)) is not None]
        clobberers_after = {}       # establisher step id -> its clobberers
        establishers = []
        for s, s_atom in index.get((positive, atom.fluent()), ()):
            if s.id in (c.id, -1) or not order.before(s.id, c.id):
                continue
            if (unifier := views.unify(atom, c.id, s_atom, s.id)) is None:
                continue
            if (clobberers := clobberers_after.get(s.id)) is None:
                clobberers = clobberers_after[s.id] = tuple(
                    Clobberer(t.id, frozenset(k)) for t, k in clobbering
                    if t.id != s.id and order.after(t.id, s.id) and order.before(t.id, c.id))
            establishers.append(Establisher(s.id, frozenset(unifier), clobberers))
        supports.append(Support(q, c.id, tuple(establishers)))
    return tuple(supports)


def holds(formula: tuple[Support, ...], value, position) -> bool:
    """Whether FORMULA holds when each symbol x is VALUE(x) and each step id
    is at POSITION[id] in a total order."""
    def true(condition):
        return all((value(x) == value(y)) == eq for x, y, eq in condition)

    def protected(e: Establisher, c):
        return not any(true(k.condition) and position[e.step] < position[k.step] < position[c] for k in e.clobberers)

    return all(any(true(e.condition) and position[e.step] < position[sp.step] and protected(e, sp.step)
                   for e in sp.establishers)
               for sp in formula)


class _Encoding:
    """FORMULA as z3 constraints, with a time for each step of PLAN and an
    integer for each unbound variable, indexing the objects of PROBLEM.

    The terms are built through z3's C API and each is built once per
    encoding (values, conditions, orderings and clobberer protections are
    cached), but they are the same terms, created and asserted in the same
    order, as z3.And/z3.Or over the formula would give: z3 hash-conses
    terms, so the solver sees the same input and returns the same cores."""

    def __init__(self, plan: Plan, formula: tuple[Support, ...], problem: Problem, track: bool = True):
        """With TRACK false, the supports are asserted plainly rather than
        tracked by support{i} literals, which z3 solves several times
        faster (it can preprocess); tracked_solver() then gives a solver
        whose unsat cores name the supports."""
        self.plan, self.problem = plan, problem
        self.index = {o: i for i, o in enumerate(problem.all_objects)}
        self.variables = {}
        self.solver = z3.Solver()
        self.time = {s.id: z3.Int(f"t{s.id}") for s in plan.steps}
        self._ctx = z3.main_ctx()
        self._values, self._conditions, self._before, self._protections = {}, {}, {}, {}

        self.solver.add(z3.Distinct(*self.time.values()))
        for u, vs in plan.adj_list.items():
            self.solver.add(*(self._lt(u, v) for v in vs if v != u))

        bindings = plan.bindings
        for x, node in bindings.nodes.items():
            if bindings.find(x) == x:
                self.solver.add(*(self.value(x) != self.value(y) for y in node.noncodesignation))
        for disjunction in bindings.disjunctions:
            self.solver.add(z3.Or([self.condition(a) for a in disjunction]))

        if track:
            for i, sp in enumerate(formula):
                self.solver.assert_and_track(self.support(sp), z3.Bool(f"support{i}"))
        else:
            self._supports = [self.support(sp) for sp in formula]
            self._base = list(self.solver.assertions())     # incl. the domains support() added
            self.solver.add(*self._supports)

    def tracked_solver(self) -> z3.Solver:
        """A solver for an encoding built with TRACK false, with the same
        constraints but each support tracked by a support{i} literal."""
        solver = z3.Solver()
        solver.add(*self._base)
        for i, term in enumerate(self._supports):
            solver.assert_and_track(term, z3.Bool(f"support{i}"))
        return solver

    def value(self, x):
        term = self._values.get(x)
        if term is None:
            bindings = self.plan.bindings
            root = bindings.find(x)
            if (constant := bindings.get_grounding(root)) is not None:
                term = z3.IntVal(self.index[constant])
            else:
                if root not in self.variables:
                    v = self.variables[root] = z3.Int(f"{root.name}{root.num}")
                    self.solver.add(z3.Or([v == self.index[o] for o in self.problem.objects(root.type)]))
                term = self.variables[root]
            self._values[x] = term
        return term

    def _app(self, mk, terms):
        """z3.And/z3.Or (MK = Z3_mk_and/Z3_mk_or) of z3 terms, without the
        Python API's argument checks."""
        args = (z3.Ast * len(terms))()
        for i, a in enumerate(terms):
            args[i] = a.as_ast()
        return z3.BoolRef(mk(self._ctx.ref(), len(terms), args), self._ctx)

    def _lt(self, u: int, v: int):
        """time[u] < time[v]"""
        term = self._before.get((u, v))
        if term is None:
            term = self._before[(u, v)] = z3.BoolRef(
                z3.Z3_mk_lt(self._ctx.ref(), self.time[u].as_ast(), self.time[v].as_ast()), self._ctx)
        return term

    def condition(self, condition):
        # cached per condition object (formula conditions are shared frozensets)
        hit = self._conditions.get(id(condition))
        if hit is not None and hit[0] is condition:
            return hit[1]
        ref, terms = self._ctx.ref(), []
        for x, y, eq in condition:
            a, b = self.value(x), self.value(y)
            # Python tries b's == / != first when b's class is a subclass of
            # a's (an IntVal against an Int), so the original built (= b a)
            if type(b) is not type(a) and isinstance(b, type(a)):
                a, b = b, a
            a, b = a.as_ast(), b.as_ast()
            if eq:
                terms.append(z3.BoolRef(z3.Z3_mk_eq(ref, a, b), self._ctx))
            else:       # x != y is Distinct(x, y) in z3's Python API
                pair = (z3.Ast * 2)(a, b)
                terms.append(z3.BoolRef(z3.Z3_mk_distinct(ref, 2, pair), self._ctx))
        term = self._app(z3.Z3_mk_and, terms)
        if isinstance(condition, frozenset):
            self._conditions[id(condition)] = (condition, term)
        return term

    def _protection(self, k: Clobberer, e: int, c: int):
        """Not(condition of K) or K before E or K after C."""
        hit = self._protections.get((id(k), e, c))
        if hit is not None and hit[0] is k:
            return hit[1]
        negated = z3.BoolRef(z3.Z3_mk_not(self._ctx.ref(), self.condition(k.condition).as_ast()), self._ctx)
        term = self._app(z3.Z3_mk_or, [negated, self._lt(k.step, e), self._lt(c, k.step)])
        self._protections[(id(k), e, c)] = (k, term)
        return term

    def support(self, sp: Support):
        """One of the establishers applies. Establishers from the same step
        with the same clobberers (e.g. the start step's, one per object a
        variable may be) are merged into one, under the disjunction of their
        conditions: Or_i(C_i and T) is encoded as Or_i(C_i) and T, so the
        ordering and protection terms T appear once per step instead of
        once per establisher (Tassos's TODO above compile_formula)."""
        c = sp.step
        groups = {}     # (step, clobberers) -> conditions, in first-seen order
        for e in sp.establishers:
            groups.setdefault((e.step, e.clobberers), []).append(e.condition)
        terms = []
        for (step, clobberers), conditions in groups.items():
            condition = (self.condition(conditions[0]) if len(conditions) == 1 else
                         self._app(z3.Z3_mk_or, [self.condition(k) for k in conditions]))
            terms.append(self._app(z3.Z3_mk_and, [condition, self._lt(step, c),
                                                  *(self._protection(k, step, c) for k in clobberers)]))
        return self._app(z3.Z3_mk_or, terms)


def ground(plan: Plan, problem: Problem, keep=lambda v: False) -> Plan:
    """PLAN with each unbound variable, except those KEEP is true of, bound
    to its value in a model of the plan's formula, so that the formula stays
    satisfiable. Raises ValueError if it is not satisfiable."""
    bindings = plan.bindings
    encoding = _Encoding(plan, compile_formula(plan), problem)
    grounded = sorted((v for v in bindings.unbound if not keep(v)), key=lambda v: (v.num, v.name))
    terms = [encoding.value(v) for v in grounded]
    if encoding.solver.check() != z3.sat:
        raise ValueError("the plan's formula is not satisfiable")
    model = encoding.solver.model()
    objects = list(problem.all_objects)
    constraints = [(v, objects[model.eval(t, model_completion=True).as_long()], True) for v, t in zip(grounded, terms)]
    if (bindings := bindings.assume(constraints)) is None:
        raise ValueError("a model of the plan's formula contradicts its bindings")
    return replace(plan, bindings=bindings)


def _show(x) -> str:
    return f"{x.name}{x.num}" if isinstance(x, Var) else str(x)


def show_plan(plan: Plan, formula: tuple[Support, ...]) -> str:
    """The steps with their parameters, the orderings, and the supports
    that some ordering or binding could break."""
    bindings = plan.bindings
    lines = ["steps:"]
    for s in sorted(plan.steps, key=lambda s: s.id):
        if s.action is not None:
            params = ", ".join(_show(bindings.get_grounding_or_variable(Var(p.name, p.type, s.id))) for p in s.action.parameters)
            lines.append(f"  {s.id}) {s.action.name}({params})")
    edges = sorted((u, v) for u, vs in plan.adj_list.items() for v in vs if u not in (0, -1) and v not in (0, -1))
    lines.append("orderings: " + (", ".join(f"{u} < {v}" for u, v in edges) or "none"))

    def show_condition(condition):
        return " and ".join(f"{_show(bindings.get_grounding_or_variable(x))} {'=' if eq else '!='} {_show(bindings.get_grounding_or_variable(y))}"
                            for x, y, eq in sorted(condition, key=str))

    steps = {s.id: s for s in plan.steps}
    lines.append("formula:")
    for sp in formula:
        # left out if an establisher always applies and must come first
        if any(not e.condition and not e.clobberers and not plan.possibly_before(steps[sp.step], steps[e.step])
               for e in sp.establishers):
            continue
        lines.append(f"  {sp.condition} at {sp.step} by one of")
        for e in sp.establishers:
            protection = "".join(f"; no {k.step} in between" + (f" where {show_condition(k.condition)}" if k.condition else "")
                                 for k in e.clobberers)
            lines.append(f"    {e.step}" + (f" if {show_condition(e.condition)}" if e.condition else "") + protection)
    return "\n".join(lines)


def _num_orderings(plan: Plan) -> int:
    """The orderings between the plan's steps, not counting the start and
    end steps."""
    return sum(1 for u, vs in plan.adj_list.items() if u not in (0, -1) for v in vs if v not in (0, -1))


# Where the additive heuristic h (ucpop/heuristic.py) enters
# the ranking key.
#   "tb": (steps, orderings, commitments, h, agenda): h only breaks ties, so
#         the first complete plan still has the fewest steps.
#   "f":  (steps + h, orderings, commitments, agenda): VHPOP's A*-style form.
#         h is not admissible (it adds up subgoal costs), so this form gives
#         NO guarantee about the returned plan: not the fewest steps, and not
#         the fewest orderings or commitments either, since those now only
#         break ties in steps + h. The argument in the comment on
#         _tie_break_key holds for "tb" only. Completeness is unaffected: h
#         only reorders the queue.
RANKING = "f"


@dataclass(eq=True, frozen=True)
class DeferredSearchNode(DisjunctiveLinkNode, POP3SearchNode):
    plan: Plan
    _h = None       # set per planner on a subclass (DeferredPOP.__init__); not a dataclass field

    @classmethod
    def _make(cls, plan: Plan, agenda):
        return cls(plan, agenda, frozenset())

    # With RANKING == "tb" (for "f" see the comment on RANKING: no guarantee):
    # Fewest steps, then fewest orderings, then fewest binding commitments.
    # An ordering, e.g. one a causal link adds, only removes executions, so
    # of two plans with the same steps the one with fewer orderings admits
    # at least as many. Neither count decreases along a branch, so the first
    # complete plan has the fewest of both.
    def _tie_break_key(self):
        # Cached on the (frozen) node: Bindings.commitments() walks every
        # binding node. Stored in __dict__ directly, so it is not a field and
        # takes no part in __eq__ or __hash__.
        key = self.__dict__.get("_tie_break_key_cache")
        if key is None:
            if type(self)._h is None:
                h = 0
            elif DOMAIN_H:
                h = type(self)._h(self, _node_domains(self))    # defined below; see DOMAIN_H
            else:
                h = type(self)._h(self)
            if RANKING == "f":
                key = (len(self.plan.steps) + h, _num_orderings(self.plan), self.plan.bindings.commitments(),
                       len(self.agenda))
            else:
                key = (len(self.plan.steps), _num_orderings(self.plan), self.plan.bindings.commitments(),
                       h, len(self.agenda))
            self.__dict__["_tie_break_key_cache"] = key
        return key


# Optional, on top of the steps + h ranking: a forward check on static
# goals. An open goal on a fluent no action changes (e.g. `reaches`) can only be linked
# from the initial step. Bindings only tighten and no step adds a static fact, so if no
# initial fact can be linked now, none ever can and the node is dead. Such children are
# dropped when generated instead of each costing an expansion later. The search spent 1,340
# of 1,947 `reaches` expansions on them at table_handover n=4. Only dead nodes are
# dropped, so the plan found should match the one without the check (checked, not assumed).
# False switches the check off.
STATIC_PRUNE = True


# Optional, on top of the static forward check: an early test for
# bindings that no grounding satisfies. Bindings misses two cases:
#   - _propagate checks each alternative of a disjunctive binding on its own, so not
#     that two disjunctions cannot hold together, e.g. on handoff n=3 one saying a robot
#     is a left robot and another saying it is a right robot;
#   - union(), which the links use, does not look at the disjunctions again, so a link
#     that binds a variable can leave a disjunction with no alternative.
# The planner finds either only once the agenda is empty, from z3 (an unsat core without
# supports), and until then expands the node and everything below it: 39,896 of 40,000
# children on handoff n=3 (scripts/handover_dead_ends.py --full).
# _disjunctions_dead finds such bindings when the child is made, in plain Python, and
# the child is dropped. Bindings only tighten below a node, so nothing below a dropped
# node could have become a plan. The test is one-sided: it may miss dead bindings, and
# must never report live ones (checked against z3 on the benchmark instances: none of
# about 17,500 dropped children was satisfiable). Bindings is not changed. False disables it.
BINDINGS_PRUNE = True


def _disjunction_domains(bindings: Bindings):
    """None if BINDINGS' disjunctions cannot all hold together, else the
    domains they imply: {variable root: set of the objects it may still
    take}; a variable that is absent is not restricted by any disjunction.
    Sound, not complete: an alternative is only ever discarded for a reason
    that rules it out under every grounding, so None is never returned for
    live bindings and a domain never leaves out an object the variable could
    take.

    First each alternative is checked against the bindings as they are now.
    (Bindings does that when a disjunction is added and in assume(), but not
    in union(), which the links use, so a later link can leave a disjunction
    with no alternative unnoticed.) Then the alternatives are checked against
    each other through their `variable = object` constraints (their pins): a
    variable that every remaining alternative of a disjunction pins can only
    take one of those objects; this is its domain, intersected over the
    disjunctions. An alternative that pins a variable outside its domain
    cannot hold and is removed, which may shrink other domains, and so on
    until nothing changes. The bindings are dead if a disjunction is left
    with no alternative."""
    if not bindings.disjunctions:
        return {}
    nodes = bindings.nodes
    resolved = {}               # symbol -> (root, root's node): each symbol is looked up once

    def resolve(x):
        if (r := resolved.get(x)) is None:
            r = resolved[x] = Bindings._get_repr(nodes, x)
        return r

    disjunctions = []
    for disjunction in bindings.disjunctions:
        alternatives = []
        for alternative in disjunction:
            pins = {}
            for x, y, eq in alternative:
                rx, node_x = resolve(x)
                ry, node_y = resolve(y)
                if rx is ry or rx == ry:
                    if eq:
                        continue
                    break       # x != y, but they are already the same
                if not eq:
                    continue
                if rx in node_y.noncodesignation or ry in node_x.noncodesignation:
                    break       # x = y, but they are already different
                if node_x.constant is not None and node_y.constant is not None:
                    if node_x.constant != node_y.constant:
                        break   # two different objects
                    continue
                if node_x.constant is None and node_y.constant is None:
                    continue    # two variables: no pin
                var, obj = (rx, node_y.constant) if node_x.constant is None else (ry, node_x.constant)
                if pins.setdefault(var, obj) != obj:
                    break       # pins one variable to two objects
            else:
                alternatives.append(pins)
        if not alternatives:
            return None
        disjunctions.append(alternatives)
    # One disjunction has nothing to conflict with, but it still gives domains (one pass).
    domains = {}                # variable -> the objects it may still take (absent: any)
    changed = True
    while changed:
        changed = False
        for i, alternatives in enumerate(disjunctions):
            alive = [pins for pins in alternatives
                     if all(obj in domains.get(var, (obj,)) for var, obj in pins.items())]
            if not alive:
                return None
            if len(alive) < len(alternatives):
                disjunctions[i], changed = alive, True
            for var in set(alive[0]).intersection(*alive[1:]):
                allowed = {pins[var] for pins in alive}
                if var in domains:
                    allowed &= domains[var]     # not empty: every alive alternative pins var inside it
                if allowed != domains.get(var):
                    domains[var], changed = allowed, True
    return domains


def _disjunctions_dead(bindings: Bindings) -> bool:
    """True if BINDINGS' disjunctions cannot all hold together (see _disjunction_domains)."""
    return _disjunction_domains(bindings) is None


# Optional, on top of the early bindings test: the heuristic respects
# the domains above. h_add prices a lifted open goal at its cheapest matching ground fact,
# and until now "matching" only looked at variables bound to one object. A variable that a
# disjunctive binding restricts to several objects (with two robots per side on handoff:
# "r is one of the right robots", from the link of reaches(r, goal)) counted as free, so
# holding(r, item) was priced at 1, the cost for a left robot, where 3 is right. Each such
# goal put f two below its true value and the search expanded those nodes first: 36,413 of
# these goals on the 22,308 nodes expanded on handoff n=5 before the budget ran out
# (counted on that run). With DOMAIN_H the minimum is taken only over
# the objects in the variable's domain. The domains are the ones the bindings test has
# just computed for the child (_bindings_dead stores them on the node), so the heuristic
# adds no second pass over the disjunctions. Only the ranking changes: no node is dropped
# because of it, so completeness is as before, and the plan returned may differ.
# False restores the previous ranking.
DOMAIN_H = True


def _node_domains(node):
    """NODE's domains (_disjunction_domains), computed at most once per node."""
    domains = node.__dict__.get("_domains_cache")
    if domains is None:
        # Not stored by _bindings_dead: the initial node, or BINDINGS_PRUNE is off.
        # Dead bindings (None) cannot be ranked better or worse by a domain: use none.
        domains = _disjunction_domains(node.plan.bindings) or {}
        node.__dict__["_domains_cache"] = domains
    return domains


class DeferredFlawType(Enum):
    UNPROTECTABLE = 0


# Formulas with at least this many clobberer terms are first checked without
# tracked supports. z3 then preprocesses them, and on pick_place n=16..20 that
# check plus the core-finding one (if unsat) beats the tracked check alone;
# on small formulas (handoff: < 100 terms, almost all unsat) setting up a
# second solver costs more than it saves. Measured crossover: between
# pick_place n=12 (2,904 terms) and n=16 (7,200).
_PLAIN_FIRST = 4000


class DeferredPOP(DisjunctiveLinking, POP3):

    def __init__(self, problem: Problem):
        check_supported(problem)
        super().__init__(problem)
        # Children are built with cls/type(self), so they keep this subclass and its heuristic.
        self._node_cls = type("DeferredSearchNode", (DeferredSearchNode,), {"_h": AddHeuristic(problem)})
        self._unprotectable = lru_cache(maxsize=None)(self._unprotectable_supports)
        # Fluents no action changes (e.g. `reaches`): only the initial step can support them.
        self.static_dropped = 0             # children dropped by the static forward check (see below)
        self.bindings_dropped = 0           # children dropped by the bindings test (_disjunctions_dead)
        self._static_cache = {}             # (goal, step id, bindings) -> linkable (see _static_dead)
        self._start_index = {}              # fluent -> initial step's effects on it (see _start_effects)
        self._static = {f.name for f in problem.fluents} - {e.fluent.fluent().name for a in problem.actions for e in a.effects}

    def _create_initial_node(self) -> DeferredSearchNode:
        start_step = PlanStep(id=0, effects=initial_values_to_conjuncts(self.problem.initial_values))
        end_step = PlanStep(id=-1, preconditions=frozenset(self.problem.goals))
        plan = Plan(steps=frozenset([start_step, end_step]),
                    adj_list=frozendict({0: frozenset({-1})}),
                    bindings=Bindings.empty(),
                    links=frozenset())
        return self._node_cls(plan, frozenset((q, end_step) for q in end_step.preconditions), frozenset())

    def formula(self, plan: Plan) -> tuple[Support, ...]:
        return compile_formula(plan)

    def _unprotectable_supports(self, plan: Plan) -> tuple[Support, ...] | None:
        """The supports in an unsatisfiable core of the plan's formula, or
        None if it is satisfiable. The core is empty when the bindings and
        orderings alone are unsatisfiable, e.g. a link bound a variable
        against a disjunctive binding."""
        formula = compile_formula(plan)
        if sum(len(e.clobberers) for sp in formula for e in sp.establishers) < _PLAIN_FIRST:
            solver = _Encoding(plan, formula, self.problem).solver
            if solver.check() == z3.sat:
                return None
        else:   # large: satisfiability first, untracked; tracked only for a core
            encoding = _Encoding(plan, formula, self.problem, track=False)
            if encoding.solver.check() == z3.sat:
                return None
            solver = encoding.tracked_solver()
            if solver.check() == z3.sat:
                raise RuntimeError("z3 disagrees with itself on the plan's formula")
        core = {str(b) for b in solver.unsat_core()}
        return tuple(sp for i, sp in enumerate(formula) if f"support{i}" in core)

    def _get_flaw(self, node: DeferredSearchNode):
        """Open goals as in POP3, then, once there are none, the supports
        that cannot all hold, which have no resolution if there are none.
        Threats and unbound variables are not flaws."""
        if node.agenda:
            return super()._get_flaw(node)
        if (supports := self._unprotectable(node.plan)) is not None:
            return supports, DeferredFlawType.UNPROTECTABLE
        return None, None

    def _is_complete(self, node: DeferredSearchNode) -> bool:
        return not node.agenda and self._unprotectable(node.plan) is None

    def _get_daughter_nodes_for_flaw(self, node: DeferredSearchNode, flaw_type: Enum, flaw):
        if flaw_type == DeferredFlawType.UNPROTECTABLE:
            children = self._get_daughter_nodes_for_unprotectable(node, flaw)
        else:
            children = super()._get_daughter_nodes_for_flaw(node, flaw_type, flaw)
        if BINDINGS_PRUNE:
            # Before the static check, which is the costlier of the two. Counted
            # apart, and charged to the caller's budget like static_dropped.
            kept = [c for c in children if not self._bindings_dead(c[0])]
            self.bindings_dropped += len(children) - len(kept)
            children = kept
        if STATIC_PRUNE:
            kept = [c for c in children if not self._static_dead(c[0])]
            # Dropped children never reach the search, so its limit (children
            # generated) doesn't see them. They are counted here so that a caller
            # can hold this variant to the same budget as one without the check.
            self.static_dropped += len(children) - len(kept)
            children = kept
        return children

    def _bindings_dead(self, node: DeferredSearchNode) -> bool:
        """True if NODE's disjunctive bindings cannot all hold (_disjunction_domains).
        Otherwise the domains are kept on the node for the heuristic (DOMAIN_H): stored
        in __dict__ like the ranking key, so they take no part in __eq__ or __hash__."""
        domains = _disjunction_domains(node.plan.bindings)
        if domains is None:
            return True
        node.__dict__["_domains_cache"] = domains
        return False

    def _static_dead(self, node: DeferredSearchNode) -> bool:
        """True if an open goal on a static fluent has no way to be linked
        under NODE's bindings, i.e. expanding it would give no children.
        Same steps as POP3._get_daughter_nodes_for_opencond, restricted to
        what can match a static goal: an existing link, or the initial
        step's facts of that fluent (no action, so no other step, adds one)."""
        start = None
        for q, step in node.agenda:
            if not (q.is_fluent_exp() and q.fluent().name in self._static):
                continue
            if any(l.condition == q and l.step_c.id == step.id for l in node.plan.links):
                continue
            # Linkability depends only on the goal and the bindings (the initial
            # step never changes), so the answer is cached on exactly those.
            key = (q, step.id, node.plan.bindings)
            if key not in self._static_cache:
                start = start or next(s for s in node.plan.steps if s.id == 0)
                self._static_cache[key] = self._static_linkable(node, start, q, step)
            if not self._static_cache[key]:
                return True
        return False

    def _static_linkable(self, node, start, q, step) -> bool:
        """Whether some initial fact unifies with static goal Q of STEP."""
        matches = []
        for e in self._start_effects(start, q.fluent().name):
            u = most_general_unification(q, step.id, e, 0, node.plan.bindings)
            if u is not None:
                matches.append((e, u))
        # Some initial fact unifies with the goal, each on its own. Earlier
        # versions went on from here to build the linked child
        # (_link_children) and called the goal unlinkable if that gave none.
        # That never happened on any benchmark instance once the bindings
        # test above runs (every drop came from "no match"), and building
        # the child was most of the search time with two robots per side:
        # 69 of 100 s on handoff n=4. A node kept here that the stricter
        # test would have dropped is found dead when its goal is expanded.
        return bool(matches)

    def _start_effects(self, start, fluent):
        """The initial step's effects on FLUENT, in _effect_sort_key order."""
        if fluent not in self._start_index:
            self._start_index[fluent] = [e for e in sorted(start.effects, key=_effect_sort_key)
                                         if e.is_fluent_exp() and e.fluent().name == fluent]
        return self._start_index[fluent]

    def _get_daughter_nodes_for_unprotectable(self, node: DeferredSearchNode, supports):
        """A new step establishing one of the preconditions of SUPPORTS."""
        steps = {s.id: s for s in node.plan.steps}
        children = []
        for sp in supports:
            for action in self.problem.actions:
                for e in sorted(action.effects, key=_effect_sort_key):
                    unifier = most_general_unification(sp.condition, sp.step, e, node.plan.highest_id + 1, node.plan.bindings)
                    if unifier is not None:
                        child, extras = node.with_new_step(action, sp.condition, steps[sp.step], e, unifier)
                        children.append((child, { "note": f"another establisher: {extras['note']}" }))
        return children
