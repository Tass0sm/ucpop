"""Time PCOP (or UCPOP/POP3) and fingerprint the plans it returns, so that an
optimization can be checked to return exactly the same plans faster.

    bench_pcop.py pick-place N [--profile FILE]   n robots x n items
    bench_pcop.py cases                           every scripts/test_planners.py problem
    --check-threats                               assert the node's threats equal a full recomputation

Each run prints one JSON line: problem, planner, outcome (solved / no plan),
seconds, expansions (flaws refined), search path length and a fingerprint of
the plan (steps, links, orderings, conditional edges and bindings). The ucpop
package is whichever is first on PYTHONPATH, so the same script measures the
baseline checkout and the optimized worktree. Timeouts are left to the caller
(`timeout 120 ...`)."""

import argparse
import cProfile
import hashlib
import io
import json
import os
import pstats
import sys
import time

from unified_planning.shortcuts import BoolType, Fluent, InstantaneousAction, Object, Problem, UserType

import ucpop
from ucpop.pcop import PCOP
from ucpop.pop3 import POP3, POP3SearchNode
from ucpop.ucpop import UCPOP
from ucpop.variable import Var


def pick_place(m, n):
    """m one-handed robots move n items from their start to their goal point
    (one start point and one goal point per item)."""
    Point, Robot, Item = UserType('Point'), UserType('Robot'), UserType('Item')
    item_at = Fluent('item_at', BoolType(), i=Item, p=Point)
    holding = Fluent('holding', BoolType(), r=Robot, i=Item)
    hand_empty = Fluent('hand_empty', BoolType(), r=Robot)

    pick = InstantaneousAction('Pick', r=Robot, i=Item, p=Point)
    r, i, p = pick.parameters
    pick.add_precondition(item_at(i, p))
    pick.add_precondition(hand_empty(r))
    pick.add_effect(item_at(i, p), False)
    pick.add_effect(holding(r, i), True)
    pick.add_effect(hand_empty(r), False)

    place = InstantaneousAction('Place', r=Robot, i=Item, p=Point)
    r, i, p = place.parameters
    place.add_precondition(holding(r, i))
    place.add_effect(holding(r, i), False)
    place.add_effect(hand_empty(r), True)
    place.add_effect(item_at(i, p), True)

    problem = Problem(f'pick_place_{m}x{n}')
    problem.add_fluent(item_at, default_initial_value=False)
    problem.add_fluent(holding, default_initial_value=False)
    problem.add_fluent(hand_empty, default_initial_value=True)
    problem.add_actions([pick, place])
    problem.add_objects([Object(f'robot{k}', Robot) for k in range(m)])
    for k in range(n):
        item, start, goal = Object(f'item{k}', Item), Object(f'item{k}_start', Point), Object(f'item{k}_goal', Point)
        problem.add_objects([item, start, goal])
        problem.set_initial_value(item_at(item, start), True)
        problem.add_goal(item_at(item, goal))
    return problem


def fingerprint(plan) -> str:
    """A hash of everything that makes up PLAN, independent of set order and of
    which variable union-find picked as a representative."""
    b = plan.bindings
    variables = sorted((x for x in b.nodes if isinstance(x, Var)), key=lambda v: (v.num, v.name))
    # each variable's class, named by its smallest member, and its grounding
    classes = {}
    for v in variables:
        classes.setdefault(b.find(v), v)
    def term(x):
        g = b.get_grounding(x)
        return str(g) if g is not None else f"{classes[b.find(x)].name}@{classes[b.find(x)].num}"
    parts = [
        sorted((s.id, s.action.name if s.action else None) for s in plan.steps),
        sorted((l.step_p.id, str(l.condition), l.step_c.id, str(sorted(map(str, getattr(l, 'when', ())))))
               for l in plan.links),
        sorted((u, v) for u, vs in plan.adj_list.items() for v in vs),
        sorted((u, v, str(sorted((term(x), term(y), eq) for x, y, eq in c)))
               for u, v, c in getattr(plan, 'conditional_edges', ())),
        [(v.name, v.num, term(v), sorted(term(o) for o in b.nodes[b.find(v)].noncodesignation)) for v in variables],
        sorted(str(sorted(str(sorted((term(x), term(y), eq) for x, y, eq in a)) for a in d)) for d in b.disjunctions),
    ]
    return hashlib.sha1(repr(parts).encode()).hexdigest()[:12]


def run(planner_class, problem, profile=None, check_threats=False):
    """Solve PROBLEM and return the JSON record, counting expansions by
    wrapping the planner's flaw refinement. With CHECK_THREATS, every child's
    threats are also recomputed from scratch, as POP3SearchNode._make does,
    and must equal those the node class found (e.g. incrementally)."""
    expansions = 0

    class Counting(planner_class):
        if check_threats and hasattr(planner_class, "node_class"):
            class node_class(planner_class.node_class):
                def _make(self, plan, agenda):
                    node = super()._make(plan, agenda)
                    full = POP3SearchNode._make.__func__(type(self), plan, agenda)
                    assert node.threats == full.threats, node.threats ^ full.threats
                    return node

        def _get_daughter_nodes_for_flaw(self, *args):
            nonlocal expansions
            expansions += 1
            return super()._get_daughter_nodes_for_flaw(*args)

    profiler = cProfile.Profile() if profile else None
    start = time.perf_counter()
    if profiler:
        profiler.enable()
    plan, path = Counting(problem).execute()
    if profiler:
        profiler.disable()
    seconds = time.perf_counter() - start
    if profiler:
        out = io.StringIO()
        pstats.Stats(profiler, stream=out).sort_stats('cumulative').print_stats(30)
        with open(profile, 'w') as f:
            f.write(out.getvalue())
    return {
        'problem': problem.name, 'planner': planner_class.__name__,
        'outcome': 'solved' if plan is not None else 'no plan',
        'seconds': round(seconds, 3), 'expansions': expansions,
        'path': len(path) if path else None,
        'plan': fingerprint(plan) if plan is not None else None,
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest='cmd', required=True)
    pp = sub.add_parser('pick-place')
    pp.add_argument('n', type=int)
    pp.add_argument('--planner', default='PCOP', choices=['PCOP', 'UCPOP'])
    pp.add_argument('--profile')
    pp.add_argument('--check-threats', action='store_true', help='compare with threats recomputed from scratch (slow)')
    cases = sub.add_parser('cases')
    cases.add_argument('--check-threats', action='store_true')
    args = parser.parse_args()

    print(f"# ucpop from {os.path.dirname(ucpop.__file__)}", file=sys.stderr)
    if args.cmd == 'pick-place':
        planner = {'PCOP': PCOP, 'UCPOP': UCPOP}[args.planner]
        print(json.dumps(run(planner, pick_place(args.n, args.n), args.profile, args.check_threats)), flush=True)
    else:
        sys.path.insert(0, os.path.dirname(__file__))
        import test_planners as t
        pop3 = [t.sticky_robots, t.robot_moves, t.robot_either, t.lamp, t.briefcase, t.blocks]
        rest = pop3 + [t.briefcase_all, t.briefcase_some, t.briefcase_together, t.briefcase_forall, t.briefcase_forall_all,
                       t.chmod, t.blocks_clear_free, t.battery, t.battery_one, t.battery_uncharged, t.paint, t.pick_place]
        for planner, problems in [(POP3, pop3), (UCPOP, rest), (PCOP, rest)]:
            for make in problems:
                print(json.dumps(run(planner, make(), check_threats=args.check_threats)), flush=True)
