#!/usr/bin/env python3
"""Fails a change that adds instructions or allocations to a benchmark case.

Builds the merge base and the working tree, counts every case of the affected suites on both under
Callgrind and compares them. The base is built with the working tree's benches over its library, so
both sides run the same bench code. Limits, suites, exclusions, budgets and accepted slowdowns live
in bench_gate.json.

Exit status: 0 no case got worse, 1 at least one did or could not be counted, 2 the gate could not
run.
"""

import argparse
import collections
import concurrent.futures
import fcntl
import io
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time

# An import must not leave ci/__pycache__ behind: an untracked file selects suites.
sys.dont_write_bytecode = True
from rules import CannotRun, require_keys, unique_keys  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CONFIG = "ci/bench_gate.json"
# A base that has this file can count with its own benches.
HARNESS = "benches/src/gate.rs"
# The bench code laid over the base. Its Cargo.lock stays, so a dependency bump shows.
OVERLAY = ("benches/Cargo.toml", "benches/src/", "benches/benches/")
METRICS = ("instructions", "allocations", "bytes")

# instructions is None when Callgrind wrote nothing for a case the suite reported.
Count = collections.namedtuple("Count", "iterations instructions allocations bytes")
Row = collections.namedtuple("Row", "case metric base head change why")


# Config


def is_text(value):
    return isinstance(value, str) and value != ""


def is_count(value, at_least=1):
    return type(value) is int and value >= at_least


def is_texts(value):
    return isinstance(value, list) and all(is_text(item) for item in value)


def is_table(value, check):
    return isinstance(value, dict) and all(is_text(k) and check(v) for k, v in value.items())


def check_section(table, checks, where):
    require_keys(table, checks, where)
    for key, check in checks.items():
        if not check(table[key]):
            raise CannotRun("%s: %s is empty or of the wrong type" % (where, key))


def is_percent(value):
    return type(value) in (int, float) and value > 0


def parse_config(text, where=CONFIG):
    """The config, with every key required and no other accepted."""
    try:
        config = json.loads(text, object_pairs_hook=unique_keys)
    except (ValueError, CannotRun) as error:
        raise CannotRun("%s: %s" % (where, error))
    require_keys(
        config, ("limits", "counting", "suites", "cases", "accepted", "selection"), where
    )
    check_section(
        config["limits"], {"why": is_text, "instructions_percent": is_percent}, where + ": limits"
    )
    check_section(
        config["counting"],
        {
            "why": is_text,
            "max_iterations": is_count,
            "iterations": lambda v: is_table(v, is_count),
            "valgrind_args": is_texts,
            "codegen_units": is_count,
            "timeout_seconds": is_count,
            "report_rows": is_count,
        },
        where + ": counting",
    )
    check_section(
        config["suites"],
        {
            "why": is_text,
            "shards": lambda v: is_table(v, is_count) and bool(v),
            "excluded": lambda v: is_table(v, is_text),
        },
        where + ": suites",
    )
    check_section(
        config["cases"],
        {
            "excluded": lambda v: is_table(v, is_text),
            "budgets": lambda v: isinstance(v, dict),
        },
        where + ": cases",
    )
    for name, budget in config["cases"]["budgets"].items():
        check_section(
            budget,
            {
                "why": is_text,
                "allocations_per_iteration": lambda v: is_count(v, 0),
                "bytes_per_iteration": lambda v: is_count(v, 0),
            },
            "%s: cases.budgets[%s]" % (where, name),
        )
    check_section(
        config["selection"],
        {"why": is_text, "run_all": is_texts, "ignored": lambda v: is_table(v, is_text)},
        where + ": selection",
    )
    if not isinstance(config["accepted"], list):
        raise CannotRun("%s: accepted must be a list" % where)
    seen = set()
    for entry in config["accepted"]:
        keys = {"case": is_text, "metric": is_text, "reason": is_text}
        removed = isinstance(entry, dict) and entry.get("metric") == "removed"
        if not removed:
            keys["percent"] = is_percent
        check_section(entry, keys, where + ": accepted entry")
        if entry["metric"] not in METRICS + ("removed",):
            raise CannotRun("%s: accepted metric %s is unknown" % (where, entry["metric"]))
        key = (entry["case"], entry["metric"])
        if key in seen:
            raise CannotRun("%s: %s is accepted twice for %s" % (where, key[0], key[1]))
        seen.add(key)
        budget = config["cases"]["budgets"].get(entry["case"])
        if budget is not None and entry["metric"] in ("allocations", "bytes"):
            raise CannotRun("%s: %s has a budget; change that instead" % (where, entry["case"]))
    for suite in config["suites"]["excluded"]:
        if suite in config["suites"]["shards"]:
            raise CannotRun("%s: suite %s is both run and excluded" % (where, suite))
    named = list(config["cases"]["excluded"]) + list(config["counting"]["iterations"])
    named += list(config["cases"]["budgets"])
    # A `removed` entry may name a whole suite, which then no longer runs.
    named += [
        e["case"] for e in config["accepted"] if e["metric"] != "removed" or "/" in e["case"]
    ]
    for name in named:
        if suite_of(name) not in config["suites"]["shards"]:
            raise CannotRun("%s: %s does not start with a suite that runs" % (where, name))
    return config


def suite_of(case):
    return case.split("/", 1)[0]


def matches_pattern(pattern, name):
    """`*` stands for any run of characters. The same rule as `matches` in gate.rs."""
    return re.fullmatch(".*".join(map(re.escape, pattern.split("*"))), name, re.S) is not None


# Which suites a change can affect


def select_suites(metadata, root, changed, config):
    """The suites to run for the changed paths, and why. `metadata` is `cargo metadata` of the
    benches workspace."""
    packages = {p["id"]: p for p in metadata["packages"]}
    benches = {
        t["name"]: p["id"]
        for p in packages.values()
        for t in p["targets"]
        if "bench" in t["kind"] and p["source"] is None
    }
    listed = set(config["suites"]["shards"]) | set(config["suites"]["excluded"])
    if set(benches) != listed:
        raise CannotRun(
            "suites in %s must name every bench target once; unlisted: %s; unknown: %s"
            % (CONFIG, sorted(set(benches) - listed), sorted(listed - set(benches)))
        )
    needs = {}
    deps = {n["id"]: n["deps"] for n in metadata["resolve"]["nodes"]}

    def uses(package, kinds):
        return [d["pkg"] for d in deps[package] if any(k["kind"] in kinds for k in d["dep_kinds"])]

    for package in set(benches.values()):
        # A bench is built with its own package's dev-dependencies, never with theirs.
        seen, todo = {package}, uses(package, (None, "build", "dev"))
        while todo:
            current = todo.pop()
            if current not in seen:
                seen.add(current)
                todo.extend(uses(current, (None, "build")))
        needs[package] = seen
    folders = {}
    for p in packages.values():
        if p["source"] is None:
            folder = os.path.relpath(os.path.dirname(p["manifest_path"]), root)
            folders[folder.replace(os.sep, "/") + "/"] = p["id"]
    run = set(config["suites"]["shards"])
    affected, causes = set(), []
    for path in sorted(changed):
        # Ignored goes first: it names folders inside ones that run everything.
        if any(matches_pattern(p, path) for p in config["selection"]["ignored"]):
            continue
        if any(matches_pattern(p, path) for p in config["selection"]["run_all"]):
            return sorted(run), "%s changed, which runs everything" % path
        inside = [f for f in folders if path.startswith(f)]
        if not inside:
            return sorted(run), "%s is in no package the gate knows, so everything runs" % path
        package = folders[max(inside, key=len)]
        found = {s for s, p in benches.items() if package in needs[p]} & run
        if found - affected:
            causes.append("%s is a dependency (%s)" % (packages[package]["name"], path))
        affected |= found
    return sorted(affected), "; ".join(causes) or "no changed file can affect a suite"


# Reading what a run wrote


def parse_callgrind(text):
    """Instructions of each dump a client request asked for, by its label."""
    counts, label, column = {}, None, 0
    for line in text.split("\n"):
        if line.startswith("part:"):
            label = None
        elif line.startswith("events:"):
            events = line.split()[1:]
            column = events.index("Ir") if "Ir" in events else 0
        elif line.startswith("desc: Trigger: Client Request: "):
            label = line[len("desc: Trigger: Client Request: ") :]
        elif label is not None and line.startswith("totals:"):
            values = line.split()[1:]
            counts[label] = int(values[column]) if column < len(values) else 0
            label = None
    return counts


def parse_report(text):
    """The cases a suite reported, and the names it left out because the config excludes them."""
    cases, excluded = {}, set()
    for line in text.split("\n"):
        fields = line.split("\t")
        if fields[0] == "case" and len(fields) == 5:
            cases[fields[1]] = tuple(int(v) for v in fields[2:])
        elif fields[0] == "excluded" and len(fields) == 2:
            excluded.add(fields[1])
        elif line:
            raise CannotRun("unreadable line in a suite report: %r" % line)
    return cases, excluded


def join_counts(suite, report_text, callgrind_text):
    """`Count`s by `suite/case` from one process, and its excluded names."""
    cases, excluded = parse_report(report_text)
    instructions = parse_callgrind(callgrind_text)
    counts = {
        "%s/%s" % (suite, name): Count(it, instructions.get(name) or None, allocs, size)
        for name, (it, allocs, size) in cases.items()
    }
    return counts, {"%s/%s" % (suite, name) for name in excluded}


# Comparing


class Outcome:
    def __init__(self):
        self.failed, self.accepted, self.improved, self.new = [], [], [], []
        self.warnings, self.notes = [], []
        self.compared = 0
        self.changes = {}

    def fail(self, case, why, metric="", base="", head="", change=""):
        self.failed.append(Row(case, metric, base, head, change, why))


def per_iteration(count, metric):
    return getattr(count, metric) / max(count.iterations, 1)


def show(value):
    return "{:,}".format(int(value)) if value == int(value) else "{:,.2f}".format(value)


def show_change(base, head):
    if base == head:
        return "0.000%"
    if not base:
        return "+%s" % show(head)
    return "%+.3f%%" % ((head - base) * 100.0 / base)


def loosened(config, base_config):
    """What the change's limit and budgets allow that the base's did not."""
    if base_config is None:
        return []
    notes = []
    was = base_config.get("limits", {}).get("instructions_percent")
    limit = config["limits"]["instructions_percent"]
    if was is not None and limit > was:
        notes.append("this change raises limits.instructions_percent from %s to %s" % (was, limit))
    old = base_config.get("cases", {}).get("budgets", {})
    new = config["cases"]["budgets"]
    for case in sorted(set(old) | set(new)):
        if case not in new:
            notes.append("this change drops the budget of %s" % case)
            continue
        for key in ("allocations_per_iteration", "bytes_per_iteration"):
            now = new[case][key]
            if case in old and now > old[case][key]:
                raised = (case, key, old[case][key], now)
                notes.append("this change raises the budget of %s: %s from %d to %d" % raised)
            elif case not in old and now:
                added = (case, key, now)
                notes.append("this change budgets %s at %s %d in place of the base's count" % added)
    return notes


def compare(base, head, config, base_config, suites, excluded, problems=(), listed=frozenset()):
    """Judges `head` against `base`, both `Count` by `suite/case`.

    `listed` names base cases the base's own benches report, so that a case removed by the change is
    seen. `problems` are (suite, message) pairs for a suite that could not be built or run.
    """
    out = Outcome()
    limit = config["limits"]["instructions_percent"]
    budgets = config["cases"]["budgets"]
    broken = set()
    for suite, message in problems:
        out.fail(suite, message)
        broken.add(suite)
    for suite in suites:
        if suite not in broken and not any(suite_of(c) == suite for c in head):
            out.fail(suite, "counted no case")
            broken.add(suite)

    # An entry the base already holds was merged: the base has its cost, so it allows nothing more.
    inherited = [e for e in (base_config or {}).get("accepted", [])]
    accepted = {(e["case"], e["metric"]): e for e in config["accepted"] if e not in inherited}
    spent = [e for e in config["accepted"] if e in inherited]
    used = set()
    out.notes += loosened(config, base_config)

    ran = (base_config or {}).get("suites", {}).get("shards", {})
    for suite in sorted(set(ran) - set(config["suites"]["shards"])):
        entry = accepted.get((suite, "removed"))
        if entry is None:
            out.fail(suite, "the base runs this suite and the head does not")
        else:
            used.add((suite, "removed"))
            out.accepted.append(Row(suite, "removed", "", "", "", entry["reason"]))

    for case in sorted((set(base) | set(listed)) - set(head)):
        if suite_of(case) in broken:
            continue
        if case in excluded:
            out.notes.append("%s is excluded and was not compared" % case)
        elif (case, "removed") in accepted:
            used.add((case, "removed"))
            out.accepted.append(
                Row(case, "removed", "", "", "", accepted[case, "removed"]["reason"])
            )
        else:
            out.fail(case, "the base has this case and the head does not")

    for case in sorted(head):
        count = head[case]
        if suite_of(case) in broken:
            continue
        if count.instructions is None:
            out.fail(case, "cannot be counted: Callgrind wrote no instruction count")
            continue
        old = base.get(case)
        budget = budgets.get(case)
        if old is None and case in listed:
            out.fail(case, "the base has this case but could not count it")
            continue
        if old is not None and old.instructions is None:
            out.fail(case, "the base could not count it")
            continue
        if old is None:
            out.new.append(
                Row(
                    case,
                    "instructions",
                    "",
                    show(per_iteration(count, "instructions")),
                    "",
                    "%s allocations" % show(per_iteration(count, "allocations")),
                )
            )
        else:
            out.compared += 1
        for metric in METRICS:
            now = per_iteration(count, metric)
            fixed = None
            if budget is not None and metric != "instructions":
                fixed = budget[metric + "_per_iteration"]
            if fixed is not None:
                if now > fixed:
                    out.fail(case, "over its budget", metric, show(fixed), show(now), "")
                continue
            if old is None:
                continue
            was = per_iteration(old, metric)
            allowed = limit if metric == "instructions" else 0
            # Exact for the whole counts: no rise hides in the division.
            rise = count.iterations and (
                getattr(count, metric) * old.iterations * 100
                > getattr(old, metric) * count.iterations * (100 + allowed)
            )
            change = show_change(was, now)
            if metric == "instructions":
                out.changes[case] = (now - was) * 100.0 / was
            entry = accepted.get((case, metric))
            row = (metric, show(was), show(now), change)
            if rise and entry is None:
                over = "more than %s%%" % limit if metric == "instructions" else "more than the base"
                out.fail(case, over, *row)
            elif rise:
                used.add((case, metric))
                if now * 100 > was * (100 + entry["percent"]):
                    why = "more than the accepted %s%%" % entry["percent"]
                    if not was:
                        why = "the base has none, so no percentage covers it; "
                        why += "replace the entry with a budget"
                    out.fail(case, why, *row)
                else:
                    out.accepted.append(Row(case, *row, entry["reason"]))
            elif entry is not None:
                used.add((case, metric))
                out.fail(case, "accepted entry is not needed; delete it", *row)
            elif now < was and (metric != "instructions" or (was - now) * 100 > was * limit):
                out.improved.append(Row(case, *row, ""))

    for key, entry in sorted(accepted.items()):
        if key not in used and suite_of(key[0]) not in broken:
            out.fail(key[0], "accepted entry names no compared case; delete it", key[1])
    changed = base_config is not None and config != base_config
    for entry in spent:
        message = "accepted entry is spent: the base already has it; delete it"
        if changed:
            out.fail(entry["case"], message + " (this change edits the config)", entry["metric"])
        else:
            out.warnings.append("%s (%s): %s" % (entry["case"], entry["metric"], message))

    for suite in sorted(set(suites) - broken):
        for pattern in config["cases"]["excluded"]:
            if suite_of(pattern) == suite and not any(matches_pattern(pattern, c) for c in excluded):
                out.fail(pattern, "excluded, but no case matches; delete the exclusion")
        for case in budgets:
            if suite_of(case) == suite and case not in head:
                out.fail(case, "has a budget, but no such case was counted")
    before = (base_config or {}).get("cases", {}).get("excluded", {})
    for pattern, reason in sorted(config["cases"]["excluded"].items()):
        if base_config is not None and pattern not in before:
            out.notes.append("this change excludes %s: %s" % (pattern, reason))
    return out


def table(title, rows, cap):
    if not rows:
        return []
    lines = ["", "### %s (%d)" % (title, len(rows)), ""]
    lines.append("| case | metric | base | head | change | note |")
    lines.append("|---|---|--:|--:|--:|---|")

    # A row without a percentage, such as a missing case, goes first: the cap must not hide it.
    def size(row):
        found = re.match(r"[+-]?[\d.]+(?=%)", row.change)
        return -abs(float(found.group())) if found else -float("inf")

    for row in sorted(rows, key=size)[:cap]:
        lines.append("| %s |" % " | ".join(str(v).replace("|", "\\|") for v in row))
    if len(rows) > cap:
        lines.append("")
        lines.append("%d more rows are in the full report." % (len(rows) - cap))
    return lines


def render(out, header, cap):
    verdict = "FAILED (%d)" % len(out.failed) if out.failed else "passed"
    lines = ["## Bench gate: %s" % verdict, ""] + header
    lines += table("Failed", out.failed, cap)
    lines += table("Accepted", out.accepted, cap)
    lines += table("Improved", out.improved, cap)
    lines += table("New cases", out.new, cap)
    if out.changes:
        low = min(out.changes, key=out.changes.get)
        high = max(out.changes, key=out.changes.get)
        spread = "No case's instructions changed."
        if out.changes[low] or out.changes[high]:
            spread = "Instructions changed between %+.3f%% (%s) and %+.3f%% (%s)." % (
                out.changes[low],
                low,
                out.changes[high],
                high,
            )
        compared = "%d cases compared (instructions and allocations are per iteration)."
        lines += ["", "%s %s" % (compared % out.compared, spread)]
    for title, items in (("Warnings", out.warnings), ("Notes", out.notes)):
        if items:
            lines += ["", "### %s" % title, ""] + ["- %s" % item for item in items[:cap]]
    return "\n".join(lines) + "\n"


# Trees, builds and runs


def lock_work(work):
    """Holds the work folder until the returned file closes. Two runs in one folder would replace
    each other's binaries while they run, which ends them in crashes."""
    handle = open(os.path.join(work, "lock"), "w")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        raise CannotRun("another bench-gate run is using %s" % work)
    return handle


def failure_line(tail):
    """What a failed suite said: from its panic on, or else its last two lines."""
    said = [t.strip() for t in tail if t.strip() and not t.startswith(("==", "note:"))]
    panics = [i for i, line in enumerate(said) if "panicked at" in line]
    said = said[panics[-1] :] if panics else said[-2:]
    return " ".join(said)[:300]


def git(*args, **kwargs):
    try:
        return subprocess.run(
            ["git", "-C", ROOT] + list(args), check=True, stdout=subprocess.PIPE, **kwargs
        ).stdout
    except (OSError, subprocess.CalledProcessError) as error:
        raise CannotRun("git %s failed: %s" % (args[0], error))


def names(*args):
    return [os.fsdecode(n) for n in git(*args).split(b"\0") if n]


def commit_tree(commit):
    """(data, mode, link target) of every file in a commit, by path."""
    files = {}
    with tarfile.open(fileobj=io.BytesIO(git("archive", "--format=tar", commit))) as archive:
        for member in archive:
            if member.isfile():
                data = archive.extractfile(member).read()
                files[member.name] = (data, member.mode & 0o777, None)
            elif member.issym():
                files[member.name] = (None, 0, member.linkname)
    return files


def working_tree(skip):
    files = {}
    for path in names("ls-files", "-z", "--cached", "--others", "--exclude-standard"):
        full = os.path.join(ROOT, path)
        if full.startswith(skip + os.sep):
            continue
        if os.path.islink(full):
            files[path] = (None, 0, os.readlink(full))
        elif os.path.isfile(full):
            with open(full, "rb") as handle:
                files[path] = (handle.read(), os.stat(full).st_mode & 0o777, None)
    return files


def write_tree(folder, files):
    """Makes `folder` hold exactly `files`, each with the time of now so that cargo rebuilds it."""
    for parent, folders, present in os.walk(folder, topdown=False):
        for name in present + [f for f in folders if os.path.islink(os.path.join(parent, f))]:
            full = os.path.join(parent, name)
            if os.path.relpath(full, folder).replace(os.sep, "/") not in files:
                os.remove(full)
        if parent != folder and not os.listdir(parent):
            os.rmdir(parent)
    for path, (data, mode, link) in files.items():
        full = os.path.join(folder, path)
        os.makedirs(os.path.dirname(full), exist_ok=True)
        if os.path.lexists(full):
            os.remove(full)
        if link is not None:
            os.symlink(link, full)
            continue
        with open(full, "wb") as handle:
            handle.write(data)
        os.chmod(full, mode)


def overlaid(base, head):
    """The base tree with the head's bench code."""
    laid = lambda path: any(path == p or (p[-1] == "/" and path.startswith(p)) for p in OVERLAY)
    files = {p: v for p, v in base.items() if not laid(p)}
    files.update((p, v) for p, v in head.items() if laid(p))
    return files


def log(message):
    print("bench-gate: %s" % message, flush=True)


class Gate:
    def __init__(self, work, config, jobs):
        self.work, self.config, self.jobs = work, config, jobs
        self.source = os.path.join(work, "src")

    def folder(self, *parts):
        path = os.path.join(self.work, *parts)
        os.makedirs(path, exist_ok=True)
        return path

    def build(self, side, files, suites):
        """Builds `suites` from `files` and returns the binaries that built, by suite.

        Every side is built in the same folder with the same target folder: a path is part of a
        symbol's hash and of panic messages, so two folders would not give the same binary.
        """
        if not suites:
            return {}
        started = time.time()
        write_tree(self.folder("src"), files)
        env = dict(os.environ)
        for name in ("RUSTFLAGS", "CARGO_ENCODED_RUSTFLAGS", "RUSTUP_TOOLCHAIN"):
            env.pop(name, None)
        env["CARGO_TARGET_DIR"] = self.folder("target")
        env["CARGO_INCREMENTAL"] = "0"
        env["CARGO_PROFILE_BENCH_CODEGEN_UNITS"] = str(self.config["counting"]["codegen_units"])
        command = ["cargo", "build", "--profile", "bench", "--features", "gate", "--keep-going"]
        command += ["--message-format=json-render-diagnostics"]
        for suite in suites:
            command += ["--bench", suite]
        # From inside the tree, so that rustup reads that side's toolchain file.
        done = subprocess.run(
            command, cwd=os.path.join(self.source, "benches"), env=env, stdout=subprocess.PIPE
        )
        binaries = {}
        for line in done.stdout.decode("utf-8", "replace").split("\n"):
            if not line.startswith("{"):
                continue
            message = json.loads(line)
            if message.get("reason") != "compiler-artifact" or not message.get("executable"):
                continue
            name = message["target"]["name"]
            if name in suites and "bench" in message["target"]["kind"]:
                binaries[name] = os.path.join(self.folder("bin", side), name)
                shutil.copy2(message["executable"], binaries[name])
        log("built %s: %d of %d suites in %.0fs" % (side, len(binaries), len(suites), time.time() - started))
        return binaries

    def plan(self, suite, shard, report, config, list_only):
        counting = config.get("counting", {})
        lines = ["mode " + ("list" if list_only else "count"), "report " + report]
        lines.append("max_iterations %d" % counting.get("max_iterations", 1))
        for pattern, n in counting.get("iterations", {}).items():
            if suite_of(pattern) == suite:
                lines.append("iterations %d %s" % (n, pattern.split("/", 1)[1]))
        for pattern in config.get("cases", {}).get("excluded", {}):
            if suite_of(pattern) == suite:
                lines.append("exclude " + pattern.split("/", 1)[1])
        lines.append("shard %d %d" % shard)
        return "\n".join(lines) + "\n"

    def run_one(self, side, suite, binary, shard, config, list_only):
        """Counts one shard of a suite. Returns (counts, excluded names, error message)."""
        started = time.time()
        stem = os.path.join(self.folder("out", side), "%s.%d" % (suite, shard[0]))
        report, output = stem + ".report", stem + ".callgrind"
        for path in (report, output):
            if os.path.exists(path):
                os.remove(path)
        with open(stem + ".plan", "w", encoding="utf-8") as handle:
            handle.write(self.plan(suite, shard, report, config, list_only))
        command = ["valgrind"]
        if list_only:
            # A native run would list cases for CPU features Valgrind hides, such as AVX-512.
            command.append("--tool=none")
        else:
            command += [
                "--tool=callgrind",
                "--instr-atstart=no",
                "--combine-dumps=yes",
                "--dump-line=no",
                "--callgrind-out-file=" + output,
            ]
        command += self.config["counting"]["valgrind_args"] + [binary]
        with tempfile.TemporaryDirectory(dir=self.folder("tmp", side)) as scratch:
            # The same short environment on both sides: its size moves the stack.
            env = {k: os.environ[k] for k in ("PATH", "HOME") if k in os.environ}
            env.update(TMPDIR=scratch, SAGAX_BENCH_GATE=stem + ".plan")
            with open(stem + ".log", "wb") as handle:
                try:
                    status = subprocess.run(
                        command,
                        cwd=scratch,
                        env=env,
                        stdin=subprocess.DEVNULL,
                        stdout=handle,
                        stderr=subprocess.STDOUT,
                        timeout=self.config["counting"]["timeout_seconds"],
                    ).returncode
                except subprocess.TimeoutExpired:
                    status = "a timeout"
        log("%s %s %d/%d: %.0fs" % (side, suite, shard[0] + 1, shard[1], time.time() - started))
        if status != 0:
            with open(stem + ".log", "rb") as handle:
                tail = handle.read().decode("utf-8", "replace").strip().split("\n")[-15:]
            print("\n".join(["--- %s %s ended with %s ---" % (side, suite, status)] + tail))
            return {}, set(), "%s ended with %s: %s" % (side, status, failure_line(tail))
        try:
            with open(report, encoding="utf-8") as handle:
                reported = handle.read()
        except OSError:
            return {}, set(), "%s wrote no report; does the suite call the harness?" % side
        dumps = ""
        if not list_only and os.path.exists(output):
            with open(output, encoding="utf-8", errors="replace") as handle:
                dumps = handle.read()
        counts, excluded = join_counts(suite, reported, dumps)
        return counts, excluded, None

    def run(self, jobs, list_only=False):
        """Runs (side, suite, binary, config) jobs. Returns counts and excluded names by side, and
        error messages by (side, suite)."""
        counts, excluded = collections.defaultdict(dict), collections.defaultdict(set)
        errors = {}
        with concurrent.futures.ThreadPoolExecutor(self.jobs) as pool:
            futures = {}
            for side, suite, binary, config in jobs:
                shards = 1 if list_only else self.config["suites"]["shards"][suite]
                for i in range(shards):
                    future = pool.submit(
                        self.run_one, side, suite, binary, (i, shards), config, list_only
                    )
                    futures[future] = (side, suite)
            for future in concurrent.futures.as_completed(futures):
                side, suite = futures[future]
                found, left_out, error = future.result()
                counts[side].update(found)
                excluded[side] |= left_out
                if error:
                    errors[side, suite] = error
        return counts, excluded, errors


def measure(gate, base_files, head_files, base_config, suites, benches_changed):
    """Builds and counts both sides. Returns what `compare` needs."""
    config = gate.config
    problems, notes = [], []
    head_bins = gate.build("head", head_files, suites)
    problems += [(s, "the head does not build; see the log") for s in suites if s not in head_bins]
    built = sorted(head_bins)
    base_bins = gate.build("base", overlaid(base_files, head_files), built)
    jobs = [("head", s, head_bins[s], config) for s in built]
    jobs += [("base", s, base_bins[s], config) for s in sorted(base_bins)]
    counts, excluded, errors = gate.run(jobs)
    for (side, suite), message in sorted(errors.items()):
        if side == "head":
            problems.append((suite, message))

    # Where the head's benches do not build or run on the base, as after an API change, the base
    # counts with its own.
    again = [s for s in built if s not in base_bins or ("base", s) in errors]
    base = {c: v for c, v in counts["base"].items() if suite_of(c) not in again}
    has_harness = HARNESS in base_files
    # The suites the base ran, by its own config: a bench target can live anywhere, so files do not
    # tell. Without that config none counts as new.
    ran = (base_config or {}).get("suites", {}).get("shards")
    there = {s for s in built if ran is None or s in ran}
    listing = []
    if benches_changed and has_harness:
        listing = [s for s in built if s in there and s not in again]
    own = {}
    if has_harness:
        # Only these: asked for a bench it lacks, cargo builds nothing.
        own = gate.build("base", base_files, sorted(there.intersection(again + listing)))
    elif benches_changed:
        notes.append("the base has no counting harness, so a removed case cannot be seen")
    own_config = base_config or config
    retry = [s for s in again if s in own]
    if retry:
        found, _, failed = gate.run([("base", s, own[s], own_config) for s in retry])
        base.update(found["base"])
        for suite in retry:
            notes.append(
                "%s: the base cannot take the head's benches and was counted with its own, so a "
                "case whose bench code changed is not like for like" % suite
            )
        problems += [(s, "%s (with its own benches)" % m) for (_, s), m in sorted(failed.items())]
    for suite in again:
        if suite not in there:
            notes.append("%s is new: the base has nothing to compare it with" % suite)
        elif suite not in own:
            why = "with its own benches either" if has_harness else "and it has no harness"
            problems.append((suite, "the base cannot run the head's benches, %s" % why))
    listed = set()
    listable = [s for s in listing if s in own]
    if listable:
        found, _, failed = gate.run(
            [("base", s, own[s], own_config) for s in listable], list_only=True
        )
        listed = set(found["base"])
        problems += [(s, "%s (listing its cases)" % m) for (_, s), m in sorted(failed.items())]
    for suite in listing:
        if suite not in own:
            problems.append((suite, "the base's benches do not build, so its cases are unknown"))
    return base, counts["head"], excluded["head"], problems, listed, notes


def cargo_metadata():
    try:
        done = subprocess.run(
            ["cargo", "metadata", "--format-version", "1", "--locked"]
            + ["--manifest-path", os.path.join(ROOT, "benches", "Cargo.toml")],
            check=True,
            stdout=subprocess.PIPE,
        )
    except (OSError, subprocess.CalledProcessError) as error:
        raise CannotRun("cargo metadata failed: %s" % error)
    return json.loads(done.stdout)


def publish(work, out, header, config):
    """Writes the full report, and prints the capped one, also to the CI job summary."""
    with open(os.path.join(work, "report.md"), "w", encoding="utf-8") as handle:
        handle.write(render(out, header, 10**9))
    short = render(out, header, config["counting"]["report_rows"])
    print(short, flush=True)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as handle:
            handle.write(short)


def run_gate(args):
    started = time.time()
    with open(os.path.join(ROOT, CONFIG), encoding="utf-8") as handle:
        config = parse_config(handle.read())
    head = git("rev-parse", "--short", "HEAD").decode().strip()
    base = git("merge-base", args.base, "HEAD").decode().strip()
    changed = set(names("diff", "--name-only", "--no-renames", "-z", base))
    changed |= set(names("ls-files", "-z", "--others", "--exclude-standard"))
    dirty = bool(git("status", "--porcelain").strip())
    suites, why = select_suites(cargo_metadata(), ROOT, changed, config)
    if args.all:
        suites, why = sorted(config["suites"]["shards"]), "--all"

    work = os.path.abspath(args.work_dir or os.path.join(ROOT, "target", "bench-gate"))
    os.makedirs(work, exist_ok=True)
    held = lock_work(work)  # noqa: F841, open until this process ends
    header = [
        "Base `%s`, head `%s`%s." % (base[:8], head, " with uncommitted changes" if dirty else ""),
        "Suites: %s (%s)." % (", ".join(suites) or "none", why),
    ]
    if not suites:
        publish(work, Outcome(), header, config)
        return 0

    if platform.system() != "Linux" or platform.machine() != "x86_64":
        raise CannotRun("counting needs Valgrind on x86_64 Linux")
    try:
        version = subprocess.run(
            ["valgrind", "--version"], check=True, stdout=subprocess.PIPE
        ).stdout.decode().strip()
    except (OSError, subprocess.CalledProcessError) as error:
        raise CannotRun("valgrind does not run: %s" % error)

    head_files = working_tree(work)
    base_files = commit_tree(base)
    base_config = None
    if CONFIG in base_files:
        base_config = json.loads(base_files[CONFIG][0])
    benches_changed = any(
        p.startswith("benches/") and not p.startswith("benches/datafusion/") for p in changed
    )
    gate = Gate(work, config, args.jobs or os.cpu_count() or 1)
    counted = measure(gate, base_files, head_files, base_config, suites, benches_changed)
    base_counts, head_counts, excluded, problems, listed, notes = counted
    out = compare(
        base_counts, head_counts, config, base_config, suites, excluded, problems, listed
    )
    out.notes += notes
    header.append(
        "Built and counted under %s in %.0f s. Valgrind has no AVX-512, so kernels and compiled "
        "code take the AVX2 path or below." % (version, time.time() - started)
    )
    with open(os.path.join(work, "cases.tsv"), "w", encoding="utf-8") as handle:
        handle.write("case\tside\titerations\tinstructions\tallocations\tbytes\n")
        for case in sorted(set(base_counts) | set(head_counts)):
            for side, counts in (("base", base_counts), ("head", head_counts)):
                if case in counts:
                    handle.write("\t".join(map(str, (case, side) + counts[case])) + "\n")
    publish(work, out, header, config)
    return 1 if out.failed else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("base", help="the ref the change is compared with, from their merge base")
    parser.add_argument("--all", action="store_true", help="run every suite, whatever changed")
    parser.add_argument("--work-dir", help="build and run folder, default target/bench-gate")
    parser.add_argument("--jobs", type=int, help="processes counted at once, default one per CPU")
    try:
        return run_gate(parser.parse_args())
    except (CannotRun, OSError) as error:
        print("bench-gate: %s" % error, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
