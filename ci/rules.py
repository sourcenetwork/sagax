#!/usr/bin/env python3
"""The repo's own rules over its tracked files: lockfiles, file size and text.

Limits, names and exceptions live in rules.json. Exit status: 0 clean, 1 a rule is broken,
2 the check could not run.
"""

import argparse
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PACKAGE_NAME = re.compile(r'^name = "([^"]+)"')

# Every key is required and no other is accepted, so a typo cannot switch a rule off.
SCHEMA = {
    "lockfiles": {"why": str, "name": str, "refused": [str], "exempt": [str]},
    "file_size": {"why": str, "suffix": str, "max_lines": int, "over": {str: int}},
    "text": {"why": str, "banned_chars": [str], "source_suffix": str, "banned_markers": [str]},
}
# Lists and tables that hold exceptions may be empty; the ones that hold rules may not.
MAY_BE_EMPTY = {"exempt", "over"}


class CannotRun(Exception):
    pass


def unique_keys(pairs):
    table = dict(pairs)
    if len(table) != len(pairs):
        keys = [key for key, _ in pairs]
        raise CannotRun("duplicate key " + ", ".join(sorted({k for k in keys if keys.count(k) > 1})))
    return table


def matches(value, kind):
    if isinstance(kind, list):
        return isinstance(value, list) and all(matches(item, kind[0]) for item in value)
    if isinstance(kind, dict):
        ((key_kind, value_kind),) = kind.items()
        return isinstance(value, dict) and all(
            matches(k, key_kind) and matches(v, value_kind) for k, v in value.items()
        )
    if kind is int:
        return type(value) is int and value > 0
    return isinstance(value, str) and value != ""


def require_keys(table, expected, where):
    if not isinstance(table, dict) or set(table) != set(expected):
        raise CannotRun("%s must hold exactly the keys %s" % (where, ", ".join(sorted(expected))))


def load_config(path):
    try:
        with open(path, encoding="utf-8") as handle:
            raw = handle.read()
        config = json.loads(raw, object_pairs_hook=unique_keys)
    except (OSError, ValueError, CannotRun) as error:
        raise CannotRun("config %s: %s" % (path, error))
    require_keys(config, SCHEMA, "config " + path)
    for section, keys in SCHEMA.items():
        require_keys(config[section], keys, "config %s: %s" % (path, section))
        for key, kind in keys.items():
            value = config[section][key]
            if not matches(value, kind) or (not value and key not in MAY_BE_EMPTY):
                raise CannotRun("config %s: %s.%s is empty or of the wrong type" % (path, section, key))
    return config, raw.split("\n")


def tracked_files(root):
    """Contents of every tracked regular file, by its path from the root."""
    try:
        listing = subprocess.run(
            ["git", "-C", root, "ls-files", "-z"], check=True, stdout=subprocess.PIPE
        ).stdout
    except (OSError, subprocess.CalledProcessError) as error:
        raise CannotRun("cannot list tracked files: %s" % error)
    for name in listing.split(b"\0"):
        if not name:
            continue
        path = os.fsdecode(name)
        full = os.path.join(root, path)
        # A file deleted but not yet staged holds nothing to check.
        if os.path.islink(full) or not os.path.isfile(full):
            continue
        with open(full, "rb") as handle:
            yield path, handle.read()


def check_lockfile(path, data, rule):
    names = 0
    for number, line in enumerate(data.decode("utf-8", "replace").split("\n"), 1):
        found = PACKAGE_NAME.match(line)
        if not found:
            continue
        names += 1
        if found[1] in rule["refused"] and path not in rule["exempt"]:
            yield path, number, "%s is an async runtime; remove the dependency that pulls it in" % found[1]
    if not names:
        yield path, 1, "no package names could be read; regenerate the lockfile with cargo"


def line_count(data):
    return data.count(b"\n") + (not data.endswith(b"\n") and data != b"")


def check_size(path, data, rule):
    lines = line_count(data)
    limit = rule["max_lines"]
    listed = rule["over"].get(path)
    if listed is None:
        if lines > limit:
            yield path, limit + 1, "%d lines, the limit is %d; split the file" % (lines, limit)
    elif lines <= limit:
        yield path, 1, "%d lines, back under the limit; remove it from file_size.over" % lines
    elif lines > listed:
        yield path, listed + 1, "grew from %d to %d lines; move code to another file" % (listed, lines)


def has_word(line, word):
    """Whether `word` is in `line` on its own, not as part of a longer name such as AUTODOC."""
    return word in line and re.search(r"(?<!\w)%s(?!\w)" % re.escape(word), line) is not None


def check_text(path, data, rule):
    source = path.endswith(rule["source_suffix"])
    # A NUL byte marks a binary file, as it does for git.
    if b"\0" in data and not source:
        return
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as error:
        yield path, data.count(b"\n", 0, error.start) + 1, "not UTF-8 text; save it as UTF-8"
        return
    for number, line in enumerate(text.split("\n"), 1):
        for char in rule["banned_chars"]:
            if char in line:
                yield path, number, "banned dash U+%04X; use a comma, a colon or a hyphen" % ord(char)
        if source:
            for marker in rule["banned_markers"]:
                if has_word(line, marker):
                    yield path, number, "%s is banned; finish the work or open an issue" % marker


def check(root, config_path):
    config, config_lines = load_config(config_path)
    locks, size, text = config["lockfiles"], config["file_size"], config["text"]
    config_name = os.path.relpath(os.path.abspath(config_path), os.path.abspath(root))
    violations = []
    lockfiles, sources = set(), set()
    markers_checked = False
    for path, data in tracked_files(root):
        if os.path.basename(path) == locks["name"]:
            lockfiles.add(path)
            violations.extend(check_lockfile(path, data, locks))
        if path.endswith(size["suffix"]):
            sources.add(path)
            violations.extend(check_size(path, data, size))
        markers_checked |= path.endswith(text["source_suffix"])
        violations.extend(check_text(path, data, text))
    # Nothing to check means the list or a name in the config is wrong.
    if not lockfiles:
        raise CannotRun("no tracked file is named %s" % locks["name"])
    if not sources:
        raise CannotRun("no tracked file ends in %s" % size["suffix"])
    if not markers_checked:
        raise CannotRun("no tracked file ends in %s" % text["source_suffix"])

    stale = [p for p in locks["exempt"] if p not in lockfiles]
    stale += [p for p in size["over"] if p not in sources]
    for path in stale:
        quoted = json.dumps(path)
        number = next((n for n, line in enumerate(config_lines, 1) if quoted in line), 1)
        violations.append((config_name, number, "%s no longer exists; remove the entry" % path))
    return sorted(violations)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--root", default=os.path.dirname(HERE), help="repository to check")
    parser.add_argument("--config", default=os.path.join(HERE, "rules.json"))
    args = parser.parse_args()
    try:
        violations = check(args.root, args.config)
    except (CannotRun, OSError) as error:
        print("rules: %s" % error, file=sys.stderr)
        return 2
    for path, number, message in violations:
        print("%s:%d: %s" % (path, number, message))
    return 1 if violations else 0


if __name__ == "__main__":
    sys.exit(main())
