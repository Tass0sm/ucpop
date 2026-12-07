"""Additive heuristic (h_add) over open goals, VHPOP-style.

h_add (Bonet & Geffner) estimates, for each ground fact, the cost of making
it true in the delete relaxation: 0 for initial facts, and
1 + sum of precondition costs for the cheapest action adding it. VHPOP uses
the sum of these costs over a partial plan's open conditions to rank plans;
DeferredPOP's open conditions are the node's agenda.

Lifted goals: an agenda goal's arguments are action parameters of its step,
which may be bound (a constant), unbound, or codesignated with other
arguments. Its cost is the minimum over the ground facts that match: bound
arguments must equal, arguments sharing a binding root must equal each other,
and unbound ones are free, or, when the caller passes the domains that the
plan's disjunctive bindings imply (deferred._disjunction_domains), free
within their domain. (Noncodesignations are ignored, which can only lower the
estimate.) Negative literals and equalities cost 0, as in the delete
relaxation.

Computed once per problem; per-node evaluation is a sum of cached lookups.
"""

import itertools
import math

from unified_planning.model import OperatorKind

from ucpop.variable import to_symbol


def _name(o):
    return o.name if hasattr(o, "name") else str(o)


def _literals(f):
    """Flatten a conjunction of literals and equalities."""
    if f.is_and():
        for a in f.args:
            yield from _literals(a)
    else:
        yield f


class AddHeuristic:
    def __init__(self, problem):
        self.problem = problem
        costs = {}
        for fe, v in problem.initial_values.items():
            if v.is_true():
                costs[(fe.fluent().name, tuple(_name(a.constant_value()) for a in fe.args))] = 0
        static = {f.name for f in problem.fluents} - {e.fluent.fluent().name for a in problem.actions for e in a.effects}
        ground = [g for a in problem.actions for g in self._ground(a, costs, static)]
        # Bellman-Ford style fixpoint; ground actions are few on the bench domains.
        changed = True
        while changed:
            changed = False
            for pre, adds in ground:
                c = 1
                for p in pre:
                    pc = costs.get(p)
                    if pc is None:
                        break
                    c += pc
                else:
                    for f in adds:
                        if c < costs.get(f, math.inf):
                            costs[f] = c
                            changed = True
        self.by_fluent = {}
        for (fl, args), c in costs.items():
            self.by_fluent.setdefault(fl, []).append((args, c))
        self._cache = {}

    def _ground(self, action, init, static):
        """(positive precondition facts, add facts) for every grounding whose
        equalities and static preconditions hold."""
        params = action.parameters
        domains = [[_name(o) for o in self.problem.objects(p.type)] for p in params]
        pre_lits = [l for pc in action.preconditions for l in _literals(pc)]
        for combo in itertools.product(*domains):
            val = dict(zip((p.name for p in params), combo))
            arg = lambda x: val[x.parameter().name] if x.node_type == OperatorKind.PARAM_EXP else _name(x.constant_value())
            pre, ok = [], True
            for l in pre_lits:
                neg = l.is_not()
                atom = l.arg(0) if neg else l
                if atom.is_equals():
                    if (arg(atom.arg(0)) == arg(atom.arg(1))) == neg:
                        ok = False
                        break
                    continue
                if neg:
                    continue                 # delete relaxation
                fact = (atom.fluent().name, tuple(arg(a) for a in atom.args))
                if fact[0] in static and fact not in init:
                    ok = False
                    break
                pre.append(fact)
            if not ok:
                continue
            adds = [(e.fluent.fluent().name, tuple(arg(a) for a in e.fluent.args))
                    for e in action.effects if e.value.is_true()]
            yield tuple(pre), tuple(adds)

    def goal_cost(self, q, step_id, bindings, domains=None):
        """Cost of open goal Q of step STEP_ID under BINDINGS. DOMAINS, if given,
        maps a variable root to the frozenset of object names it may still take."""
        total = 0
        for l in _literals(q):
            if l.is_not() or l.is_equals() or l.node_type != OperatorKind.FLUENT_EXP:
                continue
            pattern, roots = [], {}
            for a in l.args:
                s = to_symbol(a, step_id)
                if hasattr(s, "num"):                     # a Var
                    root = bindings.find(s)
                    g = bindings.get_grounding(root)
                    if g is not None:
                        pattern.append(("c", _name(g.object() if hasattr(g, "object") else g)))
                    elif domains and root in domains:
                        pattern.append(("v", roots.setdefault(root, len(roots)), domains[root]))
                    else:
                        pattern.append(("v", roots.setdefault(root, len(roots))))
                else:
                    pattern.append(("c", _name(s)))
            total += self._match(l.fluent().name, tuple(pattern))
            if total == math.inf:
                return total
        return total

    def _match(self, fluent, pattern):
        key = (fluent, pattern)
        if key not in self._cache:
            best = math.inf
            for args, c in self.by_fluent.get(fluent, ()):
                seen = {}
                # ("c", name): must equal; ("v", k): equal to the other k's; ("v", k, names): and in names
                if all((args[i] == p[1]) if p[0] == "c"
                       else (seen.setdefault(p[1], args[i]) == args[i] and (len(p) == 2 or args[i] in p[2]))
                       for i, p in enumerate(pattern)):
                    best = min(best, c)
            self._cache[key] = best
        return self._cache[key]

    def __call__(self, node, domains=None):
        """h of a search node: sum over its agenda goals. DOMAINS, if given, is
        {variable root: set of objects} from the node's disjunctive bindings."""
        b = node.plan.bindings
        if domains:
            domains = {root: frozenset(_name(o.object() if hasattr(o, "object") else o) for o in objs)
                       for root, objs in domains.items()}
        return sum(self.goal_cost(q, step.id, b, domains) for q, step in node.agenda)
