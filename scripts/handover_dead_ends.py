"""Handover with two robots per side: where DeferredPOP's search goes dead,
and the path to one dead end.

The problem. n items start left of a wall and must end right of it.
ceil(n/2) "left" robots reach the start points and the handover point,
ceil(n/2) "right" robots reach the handover point and the goal points, so
every item needs Pick/Place by a left robot and then Pick/Place by a right
robot. From n=3 on there are two robots per side, and `reaches` is linked
from the initial step through disjunctive bindings ("r is left0 or left1").
(The comments in ucpop/deferred.py call this problem "handoff".)

What goes wrong. The search builds partial plans whose bindings can no
longer all hold, e.g. one disjunction says a robot variable is a left robot
and another says it is a right robot. Bindings does not notice (it checks
each alternative of a disjunction on its own, and union() does not look at
the disjunctions again), so such a node is expanded, and everything below
it, until the agenda is empty and z3 returns a core without supports.

What this script does.
  1. Runs DeferredPOP and asks z3, for every child the search generates,
     whether the child's orderings + bindings alone are still satisfiable
     (deferred._Encoding with an empty formula). If not, the child is
     "dead": nothing below it can become a plan.
  2. At the first dead child whose parent was alive it prints the path from
     the root: per expansion, the open goal resolved and what that added.
     Then the dead child's plan and a smallest contradictory subset of its
     constraints. By default it stops there.
  3. With --full it runs the search to its end and prints the totals.

On a branch that has the early test (deferred.BINDINGS_PRUNE), dead children
are dropped inside the planner and the script sees none; --no-early-test
switches the test off to show the behaviour without it.

Run:
    uv run python scripts/handover_dead_ends.py                  # n=3, stop at the first dead end
    uv run python scripts/handover_dead_ends.py --full           # totals over the whole search (minutes)
    uv run python scripts/handover_dead_ends.py --pdb            # breakpoint at the first dead end
    uv run python scripts/handover_dead_ends.py -n 4 --no-early-test
"""

import argparse
import collections
import logging
import time

import z3
from unified_planning.shortcuts import BoolType, Fluent, InstantaneousAction, Object, Problem, UserType

import ucpop.deferred as deferred
import ucpop.pop3 as pop3
from ucpop.deferred import DeferredPOP, _Encoding
from ucpop.variable import Var


def handover(n: int) -> Problem:
    """n items, ceil(n/2) left robots and ceil(n/2) right robots (see the module text)."""
    Point, Robot, Item = UserType("Point"), UserType("Robot"), UserType("Item")
    item_at = Fluent("item_at", BoolType(), i=Item, p=Point)
    holding = Fluent("holding", BoolType(), r=Robot, i=Item)
    hand_empty = Fluent("hand_empty", BoolType(), r=Robot)
    reaches = Fluent("reaches", BoolType(), r=Robot, p=Point)       # static

    pick = InstantaneousAction("Pick", r=Robot, i=Item, p=Point)
    r, i, p = pick.parameters
    for pre in (reaches(r, p), item_at(i, p), hand_empty(r)):
        pick.add_precondition(pre)
    pick.add_effect(item_at(i, p), False)
    pick.add_effect(holding(r, i), True)
    pick.add_effect(hand_empty(r), False)

    place = InstantaneousAction("Place", r=Robot, i=Item, p=Point)
    r, i, p = place.parameters
    for pre in (reaches(r, p), holding(r, i)):
        place.add_precondition(pre)
    place.add_effect(holding(r, i), False)
    place.add_effect(hand_empty(r), True)
    place.add_effect(item_at(i, p), True)

    pr = Problem(f"handover_{n}")
    pr.add_fluent(item_at, default_initial_value=False)
    pr.add_fluent(holding, default_initial_value=False)
    pr.add_fluent(hand_empty, default_initial_value=True)
    pr.add_fluent(reaches, default_initial_value=False)
    pr.add_actions([pick, place])

    k = max(1, (n + 1) // 2)
    left = [f"w{j}_start" for j in range(n)] + ["handover"]
    right = ["handover"] + [f"w{j}_goal" for j in range(n)]
    points = {name: Object(name, Point) for name in sorted({*left, *right})}
    pr.add_objects(points.values())
    for side, names in (("left", left), ("right", right)):
        for j in range(k):
            robot = Object(f"{side}{j}", Robot)
            pr.add_object(robot)
            for name in names:
                pr.set_initial_value(reaches(robot, points[name]), True)
    for j in range(n):
        item = Object(f"w{j}", Item)
        pr.add_object(item)
        pr.set_initial_value(item_at(item, points[f"w{j}_start"]), True)
        pr.add_goal(item_at(item, points[f"w{j}_goal"]))
    return pr


# --------------------------------------------------------------------------- printing

def _name(x) -> str:
    return f"{x.name}{x.num}?" if isinstance(x, Var) else str(x)


def _step(plan, st) -> str:
    """'4: Pick(r4?, w0, w0_start)': a step with its arguments as bound so far."""
    if st.action is None:
        return f"{st.id}: {'start' if st.id == 0 else 'goal'}"
    b, args = plan.bindings, []
    for p in st.action.parameters:
        v = Var(p.name, p.type, st.id)
        g = b.get_grounding(b.find(v))
        args.append(str(g) if g is not None else _name(v))
    return f"{st.id}: {st.action.name}({', '.join(args)})"


def _orderings(plan) -> set:
    return {(u, v) for u, vs in plan.adj_list.items() for v in vs if u not in (0, -1) and v not in (0, -1)}


def _links(plan) -> set:
    return {f"{l.step_p.id} -{l.condition}-> {l.step_c.id}" for l in plan.links}


def _disjunctions(plan) -> list:
    return ["  OR  ".join("(" + " and ".join(f"{_name(x)} {'=' if eq else '!='} {_name(y)}"
                                               for x, y, eq in sorted(alt, key=str)) + ")"
                          for alt in sorted(d, key=str))
            for d in plan.bindings.disjunctions]


def describe(plan) -> str:
    out = ["  steps:"] + [f"    {_step(plan, st)}" for st in sorted(plan.steps, key=lambda s: s.id)]
    out.append("  orderings (u < v): " + ", ".join(f"{u}<{v}" for u, v in sorted(_orderings(plan))))
    out.append("  causal links (producer -condition-> consumer):")
    out += [f"    {l}" for l in sorted(_links(plan))]
    out.append("  disjunctive bindings (one alternative of each line must hold):")
    out += [f"    {d}" for d in _disjunctions(plan)]
    return "\n".join(out)


def describe_expansion(parent, child) -> str:
    """What the search did to get from PARENT to CHILD."""
    pp, cp = parent.plan, child.plan
    resolved = [f"{q} of step {_step(pp, st)}" for q, st in parent.agenda if (q, st) not in child.agenda]
    old_ids = {st.id for st in pp.steps}
    out = ["  resolved open goal: " + ("; ".join(resolved) or "(none: an unprotectable support was repaired)")]
    for st in sorted(cp.steps, key=lambda s: s.id):
        if st.id not in old_ids:
            out.append(f"    new step      {_step(cp, st)}")
    for l in sorted(_links(cp) - _links(pp)):
        out.append(f"    new link      {l}")
    for u, v in sorted(_orderings(cp) - _orderings(pp)):
        out.append(f"    new ordering  {u}<{v}")
    before = collections.Counter(_disjunctions(pp))
    for d in _disjunctions(cp):
        if before[d]:
            before[d] -= 1
        else:
            out.append(f"    new binding   {d}")
    return "\n".join(out)


def _constant(e):
    """True/False for an equality between two objects (decided), else None."""
    if z3.is_eq(e) and all(z3.is_int_value(c) for c in e.children()):
        return e.arg(0).as_long() == e.arg(1).as_long()
    return None


def _pretty(e, objects) -> str:
    """A z3 constraint of the encoding with object numbers turned back into
    names. Alternatives that compare two different objects are left out, and
    so are conjuncts that compare an object with itself."""
    if z3.is_int_value(e):
        return str(objects[e.as_long()])
    if z3.is_or(e):
        alive = [c for c in e.children()
                 if not any(_constant(x) is False for x in (c.children() if z3.is_and(c) else [c]))]
        return "  OR  ".join(f"({_pretty(c, objects)})" for c in alive) or "(no alternative left)"
    if z3.is_and(e):
        return " and ".join(_pretty(c, objects) for c in e.children() if _constant(c) is not True) or "true"
    if z3.is_not(e):
        return f"not ({_pretty(e.arg(0), objects)})"
    if z3.is_eq(e) or z3.is_distinct(e):
        return f" {'=' if z3.is_eq(e) else '!='} ".join(_pretty(c, objects) for c in e.children())
    return " ".join(e.sexpr().split())      # orderings (< t4 t1), domains (<= 0 r4), ...


def smallest_contradiction(plan, problem) -> list:
    """An unsatisfiable subset of PLAN's orderings + bindings that becomes
    satisfiable when any one member is removed (z3's core, then deletion)."""
    enc = _Encoding(plan, (), problem)
    assertions = list(enc.solver.assertions())

    def unsat(idx):
        s = z3.Solver()
        s.add(*(assertions[i] for i in idx))
        return s.check() == z3.unsat

    s = z3.Solver()
    for i, a in enumerate(assertions):
        s.assert_and_track(a, z3.Bool(f"a{i}"))
    assert s.check() == z3.unsat
    core = sorted(int(str(b)[1:]) for b in s.unsat_core())
    for i in list(core):
        rest = [j for j in core if j != i]
        if unsat(rest):
            core = rest
    objects = list(problem.all_objects)
    return [_pretty(assertions[i], objects) for i in core], len(assertions)


# --------------------------------------------------------------------------- the run

class _FirstDeadEnd(Exception):
    pass


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-n", type=int, default=3, help="items (default 3: two robots per side)")
    ap.add_argument("--full", action="store_true", help="run the whole search and print totals")
    ap.add_argument("--pdb", action="store_true", help="breakpoint at the first dead end (path, parent, child in scope)")
    ap.add_argument("--no-early-test", action="store_true", help="switch off deferred.BINDINGS_PRUNE, where it exists")
    ap.add_argument("--search-limit", type=int, default=40000, help="children generated before the search gives up")
    args = ap.parse_args()
    logging.disable(logging.CRITICAL)

    has_early_test = hasattr(deferred, "BINDINGS_PRUNE")
    if args.no_early_test and has_early_test:
        deferred.BINDINGS_PRUNE = False
    print(f"handover n={args.n}; early test for dead bindings: "
          + (("on" if deferred.BINDINGS_PRUNE else "switched off") if has_early_test else "not on this branch"))

    problem = handover(args.n)
    count = collections.Counter()
    cache = {}          # (orderings, bindings) -> dead?
    parent_of = {}      # id(child node) -> parent node, until the first dead end is found
    keep = []           # keeps those nodes alive so the ids stay valid
    found = {}

    def dead(plan) -> bool:
        key = (plan.adj_list, plan.bindings)
        if key not in cache:
            cache[key] = _Encoding(plan, (), problem).solver.check() == z3.unsat
        return cache[key]

    inner = pop3.best_first_search

    def search(initial_state, daughters_fn, goal_p, rank_fn, limit, *a, **k):
        def daughters(node):
            kids, extras = daughters_fn(node)
            count["expansions"] += 1
            parent_dead = dead(node.plan)
            count["expansions of a node that was already dead"] += parent_dead
            for kid in kids:
                child = kid[0] if isinstance(kid, tuple) else kid
                child_dead = dead(child.plan)
                count["children generated"] += 1
                count["children dead when generated"] += child_dead
                count["  of those, parent still alive (the expansions that go wrong)"] += child_dead and not parent_dead
                count["children alive below a dead parent (must be 0)"] += parent_dead and not child_dead
                if not found:
                    parent_of[id(child)] = node
                    keep.append(child)
                    if child_dead and not parent_dead:
                        path = [child]
                        while id(path[-1]) in parent_of:
                            path.append(parent_of[id(path[-1])])
                        found.update(path=path[::-1], expansion=count["expansions"])
                        parent_of.clear()
                        keep.clear()
                        if not args.full:
                            raise _FirstDeadEnd
            return kids, extras
        return inner(initial_state, daughters, goal_p, rank_fn, limit, *a, **k)

    pop3.best_first_search = search
    planner, plan, t = DeferredPOP(problem), None, time.perf_counter()
    try:
        plan, _ = planner.execute(search_limit=args.search_limit)
        outcome = f"plan with {len(plan.steps) - 2} steps" if plan else "no plan (search limit or exhausted)"
    except _FirstDeadEnd:
        outcome = "stopped at the first dead end (--full runs the whole search)"
    finally:
        pop3.best_first_search = inner
    print(f"{outcome}; {time.perf_counter() - t:.1f} s including this script's z3 checks")
    for k, v in count.items():
        print(f"  {k}: {v}")
    for attr, what in (("static_dropped", "children dropped by the static forward check"),
                       ("bindings_dropped", "children dropped by the early test for dead bindings")):
        if hasattr(planner, attr):
            print(f"  {what} (inside the planner, not seen above): {getattr(planner, attr)}")

    if not found:
        print("no child was dead when generated with its parent alive.")
        return
    path = found["path"]
    print(f"\n== path to the first dead end (expansion {found['expansion']} of the search; {len(path) - 1} steps from the root)")
    for depth, (parent, child) in enumerate(zip(path, path[1:]), 1):
        last = depth == len(path) - 1
        print(f"[{depth}]" + ("  <-- this expansion makes the bindings contradictory" if last else ""))
        print(describe_expansion(parent, child))
    child = path[-1]
    print("\n== the dead child")
    print(describe(child.plan))
    core, total = smallest_contradiction(child.plan, problem)
    print(f"  a smallest contradictory subset of its orderings + bindings ({len(core)} of {total} constraints;"
          " r4 = parameter r of step 4):")
    for c in core:
        print(f"    {c}")
    print(f"  open goals left on its agenda: {len(child.agenda)}")
    if args.pdb:
        parent = path[-2]
        breakpoint()    # path (root .. dead child), parent, child, problem, planner


if __name__ == "__main__":
    main()
