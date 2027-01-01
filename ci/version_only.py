#!/usr/bin/env python3
"""Says whether the change from one commit to another moves the version and nothing else.

That is: the workspace version changed, Cargo.toml and the lockfiles differ only where they name it,
they all agree, and the only other file that may differ is CHANGELOG.md. CI then skips the jobs a
version cannot break, so every doubt answers false.

Prints GitHub step outputs: version_only=true or false, and for a version-only change that cannot be
released also unreleasable=<why>. Exit status: 0 answered, 3 unreleasable, 2 could not tell.
"""

import argparse
import fnmatch
import json
import os
import posixpath
import subprocess
import sys
import tempfile

try:
    import tomllib
except ImportError:
    # macOS's own python3 is older than 3.11; its pip carries the parser tomllib was made from.
    from pip._vendor import tomli as tomllib

HERE = os.path.dirname(os.path.abspath(__file__))
CHANGELOG = "CHANGELOG.md"
MANIFEST = "Cargo.toml"
LOCKFILE = "Cargo.lock"
RELEASE = ".github/workflows/release.sh"
FILE_MODES = {"100644", "100755"}


class CannotRun(Exception):
    pass


class MoreThanTheVersion(Exception):
    """The change is more than the version, or may be."""


def git(root, *args):
    try:
        return subprocess.run(
            ["git", "-C", root] + list(args), check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE
        ).stdout
    except subprocess.CalledProcessError as error:
        raise CannotRun("git %s: %s" % (args[0], error.stderr.decode("utf-8", "replace").strip()))
    except OSError as error:
        raise CannotRun("git: %s" % error)


def blob(root, commit, path):
    return git(root, "cat-file", "blob", "%s:%s" % (commit, path))


def toml(root, commit, path):
    try:
        return tomllib.loads(blob(root, commit, path).decode("utf-8"))
    except (CannotRun, UnicodeDecodeError, tomllib.TOMLDecodeError) as error:
        raise MoreThanTheVersion("%s cannot be read: %s" % (path, error))


def edited_files(root, base, head):
    """The changed files to compare. Any change that a version bump does not make is refused."""
    raw = git(
        root, "diff", "--raw", "-z", "--no-renames", "--ignore-submodules=none", base, head
    ).split(b"\0")[:-1]
    edited = set()
    for meta, name in zip(raw[::2], raw[1::2]):
        old_mode, new_mode, _, _, status = meta.decode("ascii")[1:].split(" ")
        path = os.fsdecode(name)
        if status != "M":
            what = {"A": "was added", "D": "was deleted"}.get(status, "changed its type")
            raise MoreThanTheVersion("%s %s" % (path, what))
        if old_mode != new_mode or old_mode not in FILE_MODES:
            raise MoreThanTheVersion("%s changed its mode or is not a regular file" % path)
        if path != CHANGELOG and path != MANIFEST and posixpath.basename(path) != LOCKFILE:
            raise MoreThanTheVersion("%s changed" % path)
        edited.add(path)
    return edited


def workspace_crates(root, commit, manifest, files):
    """The folder of every member that takes the workspace's version, by crate name."""
    members = manifest["workspace"]["members"]
    crates = {}
    for path in files:
        folder, name = posixpath.split(path)
        if name == MANIFEST and any(fnmatch.fnmatchcase(folder, member) for member in members):
            package = toml(root, commit, path)["package"]
            if package.get("version") == {"workspace": True}:
                crates[package["name"]] = folder
    return crates


def blank_manifest(manifest, crates):
    """Blanks the versions a bump moves and returns them, each with where it stood."""
    workspace = manifest["workspace"]
    found = [("workspace.package", workspace["package"]["version"])]
    workspace["package"]["version"] = None
    for key, dependency in workspace.get("dependencies", {}).items():
        if not isinstance(dependency, dict) or "version" not in dependency:
            continue
        folder = crates.get(dependency.get("package", key))
        if folder is not None and posixpath.normpath(dependency.get("path", "")) == folder:
            found.append(("Cargo.toml's %s" % key, dependency["version"]))
            dependency["version"] = None
    return found


def blank_lockfile(path, lockfile, crates):
    found = []
    for package in lockfile.get("package", []):
        # A package with a source comes from a registry or git, whatever its name.
        if package["name"] in crates and "source" not in package:
            found.append(("%s's %s" % (path, package["name"]), package["version"]))
            package["version"] = None
    return found


def same(old, new):
    # As JSON text, so that 1, 1.0 and true stay different values.
    return json.dumps(old, sort_keys=True, default=repr) == json.dumps(new, sort_keys=True, default=repr)


def moved_version(root, base, head):
    """The new version, when the version is all that `head` changes."""
    edited = edited_files(root, base, head)
    files = [os.fsdecode(n) for n in git(root, "ls-tree", "-r", "-z", "--name-only", head).split(b"\0") if n]

    manifest = toml(root, head, MANIFEST)
    crates = workspace_crates(root, head, manifest, files)
    versions = blank_manifest(manifest, crates)
    old = toml(root, base, MANIFEST)
    old_version = blank_manifest(old, crates)[0][1]
    new_version = versions[0][1]
    if old_version == new_version:
        raise MoreThanTheVersion("the version is %s on both sides" % new_version)
    if not same(old, manifest):
        raise MoreThanTheVersion("Cargo.toml changes more than the version")

    # Every lockfile has to agree, the ones the change left alone too.
    for path in files:
        if posixpath.basename(path) != LOCKFILE:
            continue
        lockfile = toml(root, head, path)
        versions += blank_lockfile(path, lockfile, crates)
        if path in edited:
            before = toml(root, base, path)
            blank_lockfile(path, before, crates)
            if not same(before, lockfile):
                raise MoreThanTheVersion("%s changes more than the version" % path)

    for where, version in versions:
        if version != new_version:
            raise MoreThanTheVersion("%s is at %s, the workspace at %s" % (where, version, new_version))
    return new_version


def release_problem(root, head, version):
    """What release.sh says against releasing `version` as `head` has it, or None."""
    with tempfile.TemporaryDirectory() as tree:
        # release.sh reads the CHANGELOG.md two folders up from itself.
        for path in (RELEASE, CHANGELOG):
            copy = os.path.join(tree, path)
            os.makedirs(os.path.dirname(copy), exist_ok=True)
            with open(copy, "wb") as handle:
                handle.write(blob(root, head, path))
        done = subprocess.run(
            ["bash", os.path.join(tree, RELEASE), "v%s" % version, "--check"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
    if done.returncode == 0:
        return None
    # One line: it becomes a step output.
    return " ".join(done.stdout.decode("utf-8", "replace").split()) or "release.sh --check failed"


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("base", help="commit the change starts from")
    parser.add_argument("head", nargs="?", default="HEAD", help="commit the change ends at")
    parser.add_argument("--root", default=os.path.dirname(HERE), help="repository to read")
    args = parser.parse_args()
    try:
        try:
            version = moved_version(args.root, args.base, args.head)
        except (MoreThanTheVersion, KeyError, TypeError, AttributeError) as reason:
            if not isinstance(reason, MoreThanTheVersion):
                reason = "a manifest or lockfile is not shaped as expected: %r" % reason
            print("not version-only: %s" % reason, file=sys.stderr)
            print("version_only=false")
            return 0
        problem = release_problem(args.root, args.head, version)
    except (CannotRun, OSError) as error:
        print("version_only: %s" % error, file=sys.stderr)
        return 2
    print("version_only=true")
    if problem:
        print("unreleasable=%s" % problem)
        print(problem, file=sys.stderr)
        return 3
    print("version-only: the version moves to %s" % version, file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
