#!/usr/bin/env python3
"""bench_gate.py over recorded Callgrind and harness output, without Valgrind or a build."""

import collections
import copy
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

sys.dont_write_bytecode = True
import bench_gate as gate  # noqa: E402
from rules import CannotRun  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))

# Cut from a run of plan_cache under callgrind-3.22.0: three dumps a client request asked for, and
# the one written at exit, whose summary has wrapped round.
RECORDED = """# callgrind format
version: 1
creator: callgrind-3.22.0
pid: 2476133
cmd:  /work/bin/head/plan_cache
part: 1


desc: I1 cache: 
desc: D1 cache: 
desc: LL cache: 

desc: Timerange: Basic block 0 - 37005
desc: Trigger: Client Request: plan_builder_canonical_encode

positions: line
events: Ir
summary: {0}


ob=(2) /work/bin/head/plan_cache
fl=(1) ???
fn=(16) sagax_plan::builder::write_u32
0 3200

totals: {0}

part: 2

desc: Timerange: Basic block 37005 - 53610
desc: Trigger: Client Request: engine_prepare_kovan_hit_1t

positions: line
events: Ir
summary: {1}

totals: {1}

part: 3

desc: Timerange: Basic block 53610 - 60000
desc: Trigger: Client Request: engine_prepare_cold_miss_full_compile

positions: line
events: Ir
summary: {2}

totals: {2}

part: 4

desc: Timerange: Basic block 60000 - 60002
desc: Trigger: Program termination

positions: line
events: Ir
summary: 18446744073709524571

totals: 8
"""

ENCODE = "plan_cache/plan_builder_canonical_encode"
HIT = "plan_cache/engine_prepare_kovan_hit_1t"
MISS = "plan_cache/engine_prepare_cold_miss_full_compile"
THREADS = "plan_cache/engine_prepare_kovan_hit_8t_concurrent"
INSTRUCTIONS = (229834, 110212, 27045)


def report(miss_allocations=58, hit_allocations=0, miss_bytes=6262, extra=""):
    return (
        "case\tplan_builder_canonical_encode\t200\t0\t0\n"
        "case\tengine_prepare_kovan_hit_1t\t200\t%d\t%d\n"
        "case\tengine_prepare_cold_miss_full_compile\t1\t%d\t%d\n"
        "excluded\tengine_prepare_kovan_hit_8t_concurrent\n%s"
        % (hit_allocations, hit_allocations * 16, miss_allocations, miss_bytes, extra)
    )


def counts(instructions=INSTRUCTIONS, **kwargs):
    return gate.join_counts("plan_cache", report(**kwargs), RECORDED.format(*instructions))[0]


CONFIG = {
    "limits": {"why": "test", "instructions_percent": 1.0},
    "counting": {
        "why": "test",
        "max_iterations": 200,
        "iterations": {},
        "valgrind_args": [],
        "codegen_units": 1,
        "timeout_seconds": 60,
        "report_rows": 10,
    },
    "suites": {"why": "test", "shards": {"plan_cache": 1}, "excluded": {}},
    "cases": {"excluded": {THREADS: "threaded"}, "budgets": {}},
    "accepted": [],
    "selection": {
        "why": "test",
        "run_all": ["ci/*", "*Cargo.lock"],
        "ignored": {"*.md": "prose", "tests/*": "tests"},
    },
}


def config(accepted=(), budgets=None, excluded=None, limit=1.0, shards=("plan_cache",)):
    made = copy.deepcopy(CONFIG)
    made["limits"]["instructions_percent"] = limit
    made["suites"]["shards"] = {suite: 1 for suite in shards}
    made["accepted"] = list(accepted)
    made["cases"]["budgets"] = budgets or {}
    if excluded is not None:
        made["cases"]["excluded"] = excluded
    return gate.parse_config(json.dumps(made))


def accept(case, percent=5, metric="instructions"):
    entry = {"case": case, "metric": metric, "reason": "worth it"}
    if metric != "removed":
        entry["percent"] = percent
    return entry


ZERO = {"why": "test", "allocations_per_iteration": 0, "bytes_per_iteration": 0}


def judge(head, base=None, cfg=None, base_config=None, listed=frozenset(), problems=()):
    cfg = cfg or config()
    base = counts() if base is None else base
    excluded = gate.join_counts("plan_cache", report(), "")[1]
    return gate.compare(
        base, head, cfg, base_config or config(), ["plan_cache"], excluded, problems, listed
    )


def failures(outcome):
    return [(row.case, row.metric, row.why) for row in outcome.failed]


def raised(percent):
    """The recorded instructions with the prepare hit that many percent higher."""
    encode, hit, miss = INSTRUCTIONS
    return (encode, int(hit * (100 + percent) / 100), miss)


class Reading(unittest.TestCase):
    def test_the_dumps_a_request_asked_for_are_read_by_label(self):
        found = gate.parse_callgrind(RECORDED.format(*INSTRUCTIONS))
        self.assertEqual(
            found,
            {
                "plan_builder_canonical_encode": 229834,
                "engine_prepare_kovan_hit_1t": 110212,
                "engine_prepare_cold_miss_full_compile": 27045,
            },
        )

    def test_a_reported_case_without_a_dump_cannot_be_counted(self):
        head = counts(extra="case\tnever_dumped\t1\t0\t0\n")
        out = judge(head)
        self.assertEqual(
            failures(out),
            [
                (
                    "plan_cache/never_dumped",
                    "",
                    "cannot be counted: Callgrind wrote no instruction count",
                )
            ],
        )

    def test_a_failed_suite_is_quoted_from_its_panic(self):
        tail = [
            "thread 'main' panicked at benches/phase0_alloc.rs:12:5:",
            "assertion `left == right` failed",
            "  left: 400",
            " right: 0",
            "note: run with `RUST_BACKTRACE=1`",
            "==12== callgrind noise",
        ]
        self.assertEqual(
            gate.failure_line(tail),
            "thread 'main' panicked at benches/phase0_alloc.rs:12:5: "
            "assertion `left == right` failed left: 400 right: 0",
        )

    def test_a_garbled_report_is_refused(self):
        with self.assertRaises(CannotRun):
            gate.parse_report("case\thalf a li")


class Comparing(unittest.TestCase):
    def test_the_same_counts_pass(self):
        out = judge(counts())
        self.assertEqual((out.failed, out.compared, out.new), ([], 3, []))

    def test_a_rise_over_the_limit_fails_that_case_only(self):
        out = judge(counts(raised(1.5)))
        self.assertEqual(failures(out), [(HIT, "instructions", "more than 1.0%")])
        self.assertIn("+1.500%", out.failed[0].change)

    def test_a_rise_under_the_limit_passes(self):
        self.assertEqual(judge(counts(raised(0.9))).failed, [])

    def test_an_improvement_is_listed(self):
        out = judge(counts(raised(-3)))
        self.assertEqual(([r.case for r in out.improved], out.failed), ([HIT], []))

    def test_a_new_case_is_listed_and_passes(self):
        base = counts()
        del base[MISS]
        out = judge(counts(), base)
        self.assertEqual(([r.case for r in out.new], out.failed), ([MISS], []))

    def test_a_missing_case_fails(self):
        head = counts()
        del head[MISS]
        self.assertEqual(
            failures(judge(head)), [(MISS, "", "the base has this case and the head does not")]
        )

    def test_a_case_only_the_base_s_own_benches_list_is_missing_too(self):
        out = judge(counts(), listed={"plan_cache/dropped"})
        self.assertEqual([r.case for r in out.failed], ["plan_cache/dropped"])

    def test_a_removal_can_be_accepted(self):
        head = counts()
        del head[MISS]
        out = judge(head, cfg=config([accept(MISS, metric="removed")]))
        self.assertEqual((out.failed, [r.case for r in out.accepted]), ([], [MISS]))

    def test_a_suite_that_did_not_run_fails(self):
        out = judge({}, problems=[("plan_cache", "head ended with 101")])
        self.assertEqual(failures(out), [("plan_cache", "", "head ended with 101")])

    def test_a_suite_that_counted_nothing_fails(self):
        out = judge({})
        self.assertIn(("plan_cache", "", "counted no case"), failures(out))

    def test_no_instructions_on_either_side_fails_the_case(self):
        encode, _, miss = INSTRUCTIONS
        zero = counts((encode, 0, miss))
        self.assertEqual(
            failures(judge(zero)),
            [(HIT, "", "cannot be counted: Callgrind wrote no instruction count")],
        )
        self.assertEqual(
            failures(judge(counts(), zero)), [(HIT, "", "the base could not count it")]
        )


class DroppedSuites(unittest.TestCase):
    def judged(self, *accepted):
        both = config(shards=("plan_cache", "scan"))
        return judge(counts(), cfg=config(accepted), base_config=both)

    def test_a_suite_the_head_no_longer_runs_fails(self):
        self.assertEqual(
            failures(self.judged()),
            [("scan", "", "the base runs this suite and the head does not")],
        )

    def test_a_deliberate_removal_is_accepted_by_the_suite_s_name(self):
        out = self.judged(accept("scan", metric="removed"))
        self.assertEqual(
            (out.failed, [(r.case, r.why) for r in out.accepted]), ([], [("scan", "worth it")])
        )

    def test_a_removal_entry_for_a_suite_that_still_runs_fails(self):
        out = judge(counts(), cfg=config([accept("plan_cache", metric="removed")]))
        self.assertEqual([r.case for r in out.failed], ["plan_cache"])


class Loosened(unittest.TestCase):
    def notes(self, head, base):
        return judge(counts(), cfg=head, base_config=base).notes

    def test_a_raised_limit_is_noted(self):
        self.assertEqual(
            self.notes(config(limit=2.0), config()),
            ["this change raises limits.instructions_percent from 1.0 to 2.0"],
        )

    def test_a_raised_or_dropped_budget_is_noted(self):
        base = config(budgets={HIT: ZERO, ENCODE: ZERO})
        head = config(budgets={HIT: dict(ZERO, bytes_per_iteration=64)})
        self.assertEqual(
            self.notes(head, base),
            [
                "this change raises the budget of %s: bytes_per_iteration from 0 to 64" % HIT,
                "this change drops the budget of %s" % ENCODE,
            ],
        )

    def test_a_new_budget_that_allows_something_is_noted(self):
        head = config(budgets={HIT: dict(ZERO, allocations_per_iteration=1)})
        note = "this change budgets %s at allocations_per_iteration 1 in place of the base's count"
        self.assertEqual(self.notes(head, config()), [note % HIT])

    def test_tighter_settings_are_not_noted(self):
        base = config(limit=2.0, budgets={HIT: dict(ZERO, bytes_per_iteration=64)})
        head = config(budgets={HIT: ZERO, ENCODE: ZERO})
        self.assertEqual(self.notes(head, base), [])


class Accepted(unittest.TestCase):
    def test_an_accepted_slowdown_passes_and_is_listed_with_its_reason(self):
        out = judge(counts(raised(3)), cfg=config([accept(HIT, 5)]))
        self.assertEqual(out.failed, [])
        self.assertEqual([(r.case, r.why) for r in out.accepted], [(HIT, "worth it")])

    def test_a_slowdown_past_the_accepted_percentage_fails(self):
        out = judge(counts(raised(7)), cfg=config([accept(HIT, 5)]))
        self.assertEqual(failures(out), [(HIT, "instructions", "more than the accepted 5%")])

    def test_an_entry_the_change_adds_and_does_not_need_fails(self):
        out = judge(counts(raised(0.5)), cfg=config([accept(HIT, 5)]))
        self.assertEqual(
            failures(out), [(HIT, "instructions", "accepted entry is not needed; delete it")]
        )

    def test_an_entry_for_a_case_nobody_counts_fails(self):
        out = judge(counts(), cfg=config([accept("plan_cache/gone", 5)]))
        self.assertEqual([r.case for r in out.failed], ["plan_cache/gone"])

    def test_a_merged_entry_does_not_fail_an_unrelated_change(self):
        merged = config([accept(HIT, 5)])
        slowed = counts(raised(3))
        out = judge(slowed, slowed, cfg=merged, base_config=merged)
        self.assertEqual(out.failed, [])
        self.assertIn("spent", out.warnings[0])

    def test_a_merged_entry_allows_no_further_slowdown(self):
        merged = config([accept(HIT, 5)])
        out = judge(counts(raised(3)), cfg=merged, base_config=merged)
        self.assertEqual(failures(out), [(HIT, "instructions", "more than 1.0%")])

    def test_a_change_to_the_config_must_delete_merged_entries(self):
        base_config = config([accept(HIT, 5)])
        edited = config([accept(HIT, 5)], budgets={HIT: ZERO})
        out = judge(counts(), cfg=edited, base_config=base_config)
        self.assertEqual(len(out.failed), 1)
        self.assertIn("spent", out.failed[0].why)


class Allocations(unittest.TestCase):
    def test_one_more_allocation_fails(self):
        out = judge(counts(miss_allocations=59))
        self.assertEqual(failures(out), [(MISS, "allocations", "more than the base")])

    def test_one_more_allocation_in_a_thousand_fails(self):
        out = judge(counts(miss_allocations=1001), counts(miss_allocations=1000))
        self.assertEqual(failures(out), [(MISS, "allocations", "more than the base")])

    def test_a_rise_in_bytes_alone_fails(self):
        out = judge(counts(miss_bytes=6263))
        self.assertEqual(failures(out), [(MISS, "bytes", "more than the base")])

    def test_a_rise_from_zero_asks_for_a_budget(self):
        out = judge(counts(hit_allocations=1), cfg=config([accept(HIT, 500, "allocations")]))
        self.assertIn(
            (
                HIT,
                "allocations",
                "the base has none, so no percentage covers it; replace the entry with a budget",
            ),
            failures(out),
        )

    def test_an_allocation_rise_can_be_accepted(self):
        out = judge(
            counts(miss_allocations=59), cfg=config([accept(MISS, 2, "allocations")])
        )
        self.assertEqual((out.failed, [r.case for r in out.accepted]), ([], [MISS]))

    def test_a_zero_budget_fails_even_when_the_base_allocates_too(self):
        cfg = config(budgets={HIT: ZERO})
        allocating = counts(hit_allocations=200)
        out = judge(allocating, allocating, cfg=cfg, base_config=cfg)
        self.assertEqual(
            failures(out),
            [(HIT, "allocations", "over its budget"), (HIT, "bytes", "over its budget")],
        )

    def test_a_zero_budget_holds(self):
        cfg = config(budgets={HIT: ZERO})
        self.assertEqual(judge(counts(), cfg=cfg, base_config=cfg).failed, [])

    def test_a_budget_for_a_case_nobody_counts_fails(self):
        cfg = config(budgets={"plan_cache/renamed": ZERO})
        self.assertEqual([r.case for r in judge(counts(), cfg=cfg).failed], ["plan_cache/renamed"])


class Config(unittest.TestCase):
    def refused(self, change):
        made = copy.deepcopy(CONFIG)
        change(made)
        with self.assertRaises(CannotRun):
            gate.parse_config(json.dumps(made))

    def test_a_broken_config_is_refused(self):
        for text in ("", "{", '{"limits": 1, "limits": 2}', "[]"):
            with self.assertRaises(CannotRun):
                gate.parse_config(text)
        self.refused(lambda c: c.pop("limits"))
        self.refused(lambda c: c.update(extra=1))
        self.refused(lambda c: c["limits"].update(instructions_percent="1"))
        self.refused(lambda c: c["counting"].pop("max_iterations"))
        self.refused(lambda c: c["cases"]["excluded"].update({THREADS: ""}))
        self.refused(lambda c: c["cases"]["excluded"].update({"no_such_suite/x": "why"}))
        self.refused(lambda c: c["accepted"].append({"case": HIT, "metric": "instructions"}))
        self.refused(lambda c: c["accepted"].extend([accept(HIT), accept(HIT, 9)]))

    def test_the_repository_s_config_is_read(self):
        with open(os.path.join(HERE, "bench_gate.json"), encoding="utf-8") as handle:
            gate.parse_config(handle.read())

    def test_a_stale_exclusion_fails(self):
        cfg = config(excluded={THREADS: "threaded", "plan_cache/gone_*": "was broken"})
        out = judge(counts(), cfg=cfg)
        self.assertEqual([r.case for r in out.failed], ["plan_cache/gone_*"])

    def test_patterns_follow_the_harness_rule(self):
        for pattern, name, expected in [
            ("a/b", "a/b", True),
            ("a/b", "a/bc", False),
            ("a/*", "a/b/c", True),
            ("a/*/reference", "a/x/y/reference", True),
            ("a/*/reference", "a/reference", False),
            ("a*a", "a", False),
            ("a.b", "axb", False),
        ]:
            self.assertEqual(gate.matches_pattern(pattern, name), expected, (pattern, name))


def metadata():
    """`cargo metadata` of two bench packages over two libraries, `one` also using `core`.

    `helper` is a dev-dependency of a bench package, `probe` one of a library.
    """

    def package(name, folder, benches=()):
        targets = [{"name": b, "kind": ["bench"]} for b in benches]
        return {
            "id": name,
            "name": name,
            "source": None,
            "manifest_path": "/repo/%s/Cargo.toml" % folder,
            "targets": targets,
        }

    def node(name, deps, dev=()):
        made = [{"pkg": d, "dep_kinds": [{"kind": None}]} for d in deps]
        made += [{"pkg": d, "dep_kinds": [{"kind": "dev"}]} for d in dev]
        return {"id": name, "deps": made}

    return {
        "packages": [
            package("bench-one", "benches", ["plan_cache"]),
            package("bench-two", "other", ["scan"]),
            package("one", "crates/one"),
            package("two", "crates/two"),
            package("core", "crates/core"),
            package("helper", "crates/helper"),
            package("probe", "crates/probe"),
        ],
        "resolve": {
            "nodes": [
                node("bench-one", ["one"], dev=["helper"]),
                node("bench-two", ["two"]),
                node("one", ["core"]),
                node("two", [], dev=["core"]),
                node("core", [], dev=["probe"]),
                node("helper", []),
                node("probe", []),
            ]
        },
    }


class Selection(unittest.TestCase):
    def selected(self, *changed, selection=None):
        cfg = copy.deepcopy(CONFIG)
        cfg["suites"]["shards"]["scan"] = 1
        cfg["selection"] = selection or cfg["selection"]
        return gate.select_suites(metadata(), "/repo", changed, cfg)[0]

    def test_a_crate_runs_the_suites_that_depend_on_it(self):
        self.assertEqual(self.selected("crates/one/src/lib.rs"), ["plan_cache"])
        self.assertEqual(self.selected("crates/core/src/lib.rs"), ["plan_cache"])
        self.assertEqual(self.selected("crates/two/src/lib.rs"), ["scan"])

    def test_prose_and_tests_run_nothing(self):
        self.assertEqual(self.selected("docs/a.md", "tests/x.rs", "crates/one/README.md"), [])

    def test_the_gate_a_lockfile_and_anything_unknown_run_everything(self):
        for path in ("ci/bench_gate.json", "benches/Cargo.lock", "Cargo.toml", "new/file"):
            self.assertEqual(self.selected("docs/a.md", path), ["plan_cache", "scan"], path)

    def test_a_bench_package_s_dev_dependencies_run_its_suites(self):
        self.assertEqual(self.selected("crates/helper/src/lib.rs"), ["plan_cache"])

    def test_a_dependency_s_dev_dependencies_run_nothing(self):
        self.assertEqual(self.selected("crates/probe/src/lib.rs"), [])

    def test_what_the_repository_ignores_inside_benches_runs_nothing(self):
        with open(os.path.join(HERE, "bench_gate.json"), encoding="utf-8") as handle:
            selection = json.load(handle)["selection"]
        ignored = ("benches/datafusion/src/lib.rs", "benches/datafusion/Cargo.lock")
        self.assertEqual(self.selected(*ignored, "benches/README.md", selection=selection), [])
        for lockfile in ("Cargo.lock", "benches/Cargo.lock"):
            self.assertEqual(
                self.selected(lockfile, selection=selection), ["plan_cache", "scan"], lockfile
            )

    def test_a_bench_target_the_config_does_not_list_is_an_error(self):
        with self.assertRaises(CannotRun):
            gate.select_suites(metadata(), "/repo", [], CONFIG)


class Report(unittest.TestCase):
    def test_the_table_names_the_case_and_caps_its_rows(self):
        # The larger rise is on the case that sorts later by name.
        head = counts(raised(50), miss_allocations=59)
        text = gate.render(judge(head), ["header"], 1)
        self.assertIn("## Bench gate: FAILED (2)", text)
        self.assertIn("| %s |" % HIT, text)
        self.assertNotIn("| %s |" % MISS, text)
        self.assertIn("1 more rows are in the full report.", text)


class Listing(unittest.TestCase):
    def test_the_cases_are_listed_on_the_cpu_they_are_counted_on(self):
        # Stands for Valgrind, which hides AVX-512: a suite run natively lists cases for it.
        scripts = {
            "valgrind": 'while [ "${1#--}" != "$1" ]; do shift; done\nUNDER=1 exec "$@"\n',
            "suite": 'report=$(sed -n "s/^report //p" "$SAGAX_BENCH_GATE")\n'
            'tier=avx512; [ -z "$UNDER" ] || tier=avx2\n'
            'printf "case\\tkernel_%s\\t0\\t0\\t0\\n" $tier >"$report"\n',
        }
        with tempfile.TemporaryDirectory() as folder:
            for name, body in scripts.items():
                path = os.path.join(folder, name)
                with open(path, "w", encoding="utf-8") as handle:
                    handle.write("#!/bin/sh\n" + body)
                os.chmod(path, 0o755)
            runner = gate.Gate(folder, config(), 1)
            suite = os.path.join(folder, "suite")
            path = folder + os.pathsep + os.environ["PATH"]
            with mock.patch.dict(os.environ, PATH=path), mock.patch.object(gate, "log"):
                found, _, error = runner.run_one(
                    "base", "plan_cache", suite, (0, 1), config(), True
                )
        self.assertEqual((list(found), error), (["plan_cache/kernel_avx2"], None))


def tree(lib, benches, suites=("plan_cache",)):
    files = {"crates/lib.rs": lib, gate.HARNESS: benches}
    files.update(("benches/benches/%s.rs" % suite, benches) for suite in suites)
    return files


class FakeGate:
    """`Gate` without a build or a run. A build is named by where its library and benches come
    from: "head", "laid" (the head's benches over the base) or "own" (the base as it is)."""

    INSTRUCTIONS = {"head": 100, "laid": 101, "own": 90}

    def __init__(self, unbuildable=(), failing=(), own_cases=("kept",), partly=()):
        self.config = config()
        self.unbuildable, self.failing, self.own_cases = unbuildable, failing, own_cases
        self.partly = partly
        self.asked, self.given = {}, {}

    def build(self, side, files, suites):
        if not suites:
            return {}
        sides = (files["crates/lib.rs"], files["benches/benches/plan_cache.rs"])
        kind = {("head", "head"): "head", ("base", "head"): "laid", ("base", "base"): "own"}[sides]
        self.asked[kind] = list(suites)
        # As cargo does: asked for a bench the tree lacks, it builds nothing.
        targets = ("benches/benches/%s.rs", "benches/benches/%s/main.rs")
        if not all(any(target % suite in files for target in targets) for suite in suites):
            return {}
        return {suite: kind for suite in suites if (kind, suite) not in self.unbuildable}

    def run(self, jobs, list_only=False):
        counts, excluded = collections.defaultdict(dict), collections.defaultdict(set)
        errors = {}
        for side, suite, kind, settings in jobs:
            self.given[kind, list_only] = settings
            if (kind, suite) in self.partly:
                # One shard counted its case and another failed.
                counts[side][suite + "/added"] = gate.Count(1, self.INSTRUCTIONS[kind], 0, 0)
            if (kind, suite) in self.failing or (kind, suite) in self.partly:
                errors[side, suite] = "%s ended with 101" % side
                continue
            for case in self.own_cases if kind == "own" else ["kept"]:
                counts[side]["%s/%s" % (suite, case)] = gate.Count(
                    1, self.INSTRUCTIONS[kind], 0, 0
                )
        return counts, excluded, errors


class Measuring(unittest.TestCase):
    KEPT = "plan_cache/kept"
    # Unlike the head's, so that the two are told apart.
    BASE = config(limit=2.0)

    def measure(
        self, fake, benches_changed=False, base=None, suites=("plan_cache",), base_config=BASE
    ):
        base = tree("base", "base") if base is None else base
        head = tree("head", "head", suites)
        made = gate.measure(fake, base, head, base_config, list(suites), benches_changed)
        names = ("base", "head", "excluded", "problems", "listed", "notes")
        return dict(zip(names, made))

    def instructions(self, counted):
        return {case: count.instructions for case, count in counted.items()}

    def test_both_sides_run_the_head_s_benches(self):
        fake = FakeGate()
        made = self.measure(fake)
        self.assertEqual(self.instructions(made["base"]), {self.KEPT: 101})
        self.assertEqual(self.instructions(made["head"]), {self.KEPT: 100})
        self.assertEqual((made["problems"], made["listed"]), ([], set()))
        self.assertEqual(sorted(fake.asked), ["head", "laid"])

    def test_a_base_that_cannot_take_the_head_s_benches_counts_with_its_own(self):
        for broken in ("unbuildable", "failing"):
            fake = FakeGate(**{broken: [("laid", "plan_cache")]})
            made = self.measure(fake)
            self.assertEqual(self.instructions(made["base"]), {self.KEPT: 90}, broken)
            self.assertEqual(made["problems"], [], broken)
            self.assertIn("counted with its own", made["notes"][0], broken)
            self.assertIs(fake.given["own", False], self.BASE, broken)

    def test_a_suite_that_half_ran_leaves_no_count_of_the_head_s_benches(self):
        made = self.measure(FakeGate(partly=[("laid", "plan_cache")]))
        self.assertEqual(self.instructions(made["base"]), {self.KEPT: 90})

    def test_changed_benches_are_compared_with_the_cases_the_base_s_own_list(self):
        fake = FakeGate(own_cases=("kept", "dropped"))
        made = self.measure(fake, benches_changed=True)
        self.assertEqual(made["listed"], {self.KEPT, "plan_cache/dropped"})
        self.assertEqual(self.instructions(made["base"]), {self.KEPT: 101})
        self.assertEqual(made["problems"], [])
        self.assertIs(fake.given["own", True], self.BASE)

    def test_a_base_whose_cases_cannot_be_listed_is_a_problem(self):
        for broken, why in (
            ("unbuildable", "the base's benches do not build, so its cases are unknown"),
            ("failing", "base ended with 101 (listing its cases)"),
        ):
            fake = FakeGate(**{broken: [("own", "plan_cache")]})
            made = self.measure(fake, benches_changed=True)
            self.assertEqual(made["problems"], [("plan_cache", why)])

    def test_a_head_that_does_not_build_or_run_is_a_problem(self):
        for broken, why in (
            ("unbuildable", "the head does not build; see the log"),
            ("failing", "head ended with 101"),
        ):
            made = self.measure(FakeGate(**{broken: [("head", "plan_cache")]}))
            self.assertEqual(made["problems"], [("plan_cache", why)])
            self.assertEqual(made["head"], {})

    def test_a_base_that_cannot_run_at_all_is_a_problem(self):
        both = [("laid", "plan_cache"), ("own", "plan_cache")]
        for broken, why in (
            ("unbuildable", "the base cannot run the head's benches, with its own benches either"),
            ("failing", "base ended with 101 (with its own benches)"),
        ):
            made = self.measure(FakeGate(**{broken: both}))
            self.assertEqual(made["problems"], [("plan_cache", why)])
            self.assertEqual(made["base"], {})

    def test_a_base_without_the_harness_cannot_fall_back(self):
        base = tree("base", "base")
        del base[gate.HARNESS]
        fake = FakeGate(unbuildable=[("laid", "plan_cache")])
        made = self.measure(fake, benches_changed=True, base=base)
        why = "the base cannot run the head's benches, and it has no harness"
        self.assertEqual(made["problems"], [("plan_cache", why)])
        self.assertIn("no counting harness", made["notes"][0])
        self.assertNotIn("own", fake.asked)

    def test_a_new_suite_is_not_asked_of_the_base_s_own_benches(self):
        both = ("plan_cache", "scan")
        fake = FakeGate()
        made = self.measure(fake, benches_changed=True, suites=both)
        self.assertEqual(fake.asked["own"], ["plan_cache"])
        self.assertEqual((made["problems"], made["listed"]), ([], {self.KEPT}))
        # It may use what the base's library lacks, and then has nothing to be compared with.
        fake = FakeGate(unbuildable=[("laid", "scan")])
        made = self.measure(fake, suites=both)
        self.assertEqual(made["problems"], [])
        self.assertEqual(made["notes"], ["scan is new: the base has nothing to compare it with"])

    def test_a_suite_the_base_ran_is_not_new_wherever_its_target_is(self):
        both = ("plan_cache", "scan")
        base = tree("base", "base")
        base["benches/benches/scan/main.rs"] = "base"
        fake = FakeGate(unbuildable=[("laid", "scan"), ("own", "scan")])
        made = self.measure(fake, base=base, suites=both, base_config=config(shards=both))
        why = "the base cannot run the head's benches, with its own benches either"
        self.assertEqual((made["problems"], made["notes"]), ([("scan", why)], []))

    def test_a_suite_the_base_excluded_is_new(self):
        # The base has its file but never ran it, and its own benches do not count it.
        both = ("plan_cache", "scan")
        fake = FakeGate(unbuildable=[("laid", "scan"), ("own", "scan")])
        base = tree("base", "base", both)
        made = self.measure(fake, benches_changed=True, base=base, suites=both)
        self.assertEqual(fake.asked["own"], ["plan_cache"])
        self.assertEqual(made["problems"], [])
        self.assertEqual(made["notes"], ["scan is new: the base has nothing to compare it with"])

    def test_without_the_base_s_config_no_suite_counts_as_new(self):
        cases = ((True, "with its own benches either"), (False, "and it has no harness"))
        for harness, why in cases:
            base = tree("base", "base")
            if not harness:
                del base[gate.HARNESS]
            fake = FakeGate(unbuildable=[("laid", "scan")])
            made = self.measure(fake, base=base, suites=("plan_cache", "scan"), base_config=None)
            problem = ("scan", "the base cannot run the head's benches, %s" % why)
            self.assertEqual((made["problems"], made["notes"]), ([problem], []), harness)


class WorkFolder(unittest.TestCase):
    def test_a_second_run_in_the_same_folder_is_refused(self):
        with tempfile.TemporaryDirectory() as work:
            held = gate.lock_work(work)
            with self.assertRaises(CannotRun):
                gate.lock_work(work)
            held.close()
            gate.lock_work(work).close()


if __name__ == "__main__":
    unittest.main()
