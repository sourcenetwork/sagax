#!/usr/bin/env python3
"""version_only.py on a throwaway workspace (a real bump, and each way a change is more than one),
and the shell that release.toml and scope.yml run around it."""

import contextlib
import os
import re
import subprocess
import sys
import tempfile
import textwrap
import unittest

from version_only import tomllib

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPT = os.path.join(HERE, "version_only.py")
RELEASE = ".github/workflows/release.sh"


def manifest(version="1.0.0", util=None, libc="0.2.0", debug="1", extra=""):
    return """[workspace]
members = ["crates/*", "tests"]
exclude = ["pbt"]

[workspace.package]
version = "%s"

[workspace.dependencies]
libc = "%s"
kit-core = { path = "crates/kit-core", version = "%s" }
util = { package = "kit-util", path = "crates/kit-util", version = "%s" }
%s
[profile.release]
debug = %s
""" % (version, libc, version, util or version, extra, debug)


def lockfile(packages):
    """`packages` as (name, version) for a path crate, (name, version, checksum) for a registry one."""
    out = ["version = 4\n"]
    for name, version, *checksum in packages:
        out.append('[[package]]\nname = "%s"\nversion = "%s"\n' % (name, version))
        if checksum:
            out.append('source = "registry+x"\nchecksum = "%s"\n' % checksum[0])
    return "\n".join(out)


def root_lock(version="1.0.0", libc=("libc", "0.2.0", "aa"), more=()):
    return lockfile(
        [("kit-core", version), ("kit-tests", "0.1.0"), ("kit-util", version), libc] + list(more)
    )


def pbt_lock(version="1.0.0", libc=("libc", "0.2.0", "aa")):
    # kit-pbt is not of the workspace, and a registry crate may share a name with a crate of it.
    return lockfile([("kit-core", version), ("kit-core", "0.0.1", "bb"), ("kit-pbt", "0.1.0"), libc])


def changelog(*versions):
    return "# Changelog\n" + "".join("\n## %s\n\n- Something.\n" % v for v in versions)


def member(name, version="version.workspace = true"):
    return '[package]\nname = "%s"\n%s\n' % (name, version)


BASE = {
    "Cargo.toml": manifest(),
    "Cargo.lock": root_lock(),
    "CHANGELOG.md": changelog("1.0.0"),
    "crates/kit-core/Cargo.toml": member("kit-core"),
    "crates/kit-core/src/lib.rs": "pub fn one() {}\n",
    "crates/kit-util/Cargo.toml": member("kit-util"),
    "tests/Cargo.toml": member("kit-tests", 'version = "0.1.0"'),
    "pbt/Cargo.lock": pbt_lock(),
}
# What releasing 1.0.1 takes and nothing more.
BUMP = {
    "Cargo.toml": "# A comment is not a change.\n" + manifest("1.0.1"),
    "Cargo.lock": root_lock("1.0.1"),
    "CHANGELOG.md": changelog("1.0.1", "1.0.0"),
    "pbt/Cargo.lock": pbt_lock("1.0.1"),
}


class Link(str):
    """A symlink's target, given where a file's content would be."""


def git_env():
    # A hook's GIT_DIR would point git at the real repository, and a user's config could sign.
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1")
    for who in ("AUTHOR", "COMMITTER"):
        env.update({"GIT_%s_NAME" % who: "t", "GIT_%s_EMAIL" % who: "t@localhost"})
    return env


def repo_file(path):
    """A file of this repository, to put in a throwaway one."""
    with open(os.path.join(HERE, os.pardir, path), "rb") as handle:
        return handle.read()


def git(root, env, *args):
    command = ["git", "-C", root] + list(args)
    return subprocess.run(command, check=True, env=env, stdout=subprocess.PIPE).stdout.decode().strip()


def commit(root, env, files, executable=()):
    """Commits `files` over what is there (None deletes) and returns the commit."""
    for path, content in files.items():
        full = os.path.join(root, path)
        if content is None:
            os.remove(full)
            continue
        os.makedirs(os.path.dirname(full), exist_ok=True)
        if isinstance(content, Link):
            if os.path.islink(full):
                os.remove(full)
            os.symlink(content, full)
            continue
        with open(full, "wb") as handle:
            handle.write(content if isinstance(content, bytes) else content.encode("utf-8"))
    git(root, env, "add", "-A", "-f")
    for path in executable:
        git(root, env, "update-index", "--chmod=+x", path)
    git(root, env, "commit", "-qm", "change", "--allow-empty")
    return git(root, env, "rev-parse", "HEAD")


class VersionOnly(unittest.TestCase):
    def run_script(self, change, base=(), executable=()):
        """Commits BASE with `base` over it, then `change`, and asks the script about the two."""
        env = git_env()
        with tempfile.TemporaryDirectory() as root:
            git(root, env, "init", "-q")
            files = dict(BASE, **{RELEASE: repo_file(RELEASE)})
            files.update(base)
            commit(root, env, files)
            commit(root, env, change, executable)
            done = subprocess.run(
                [sys.executable, SCRIPT, "--root", root, "HEAD^"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                universal_newlines=True,
                env=env,
            )
        return done.returncode, done.stdout, done.stderr

    def assert_everything_runs(self, why, change, **case):
        status, out, err = self.run_script(change, **case)
        self.assertEqual((status, out), (0, "version_only=false\n"), err)
        self.assertIn(why, err)

    def test_real_bump(self):
        status, out, err = self.run_script(BUMP)
        self.assertEqual((status, out), (0, "version_only=true\n"), err)
        self.assertIn("1.0.1", err)

    def test_bump_and_a_line_of_code(self):
        self.assert_everything_runs(
            "lib.rs changed", dict(BUMP, **{"crates/kit-core/src/lib.rs": "pub fn two() {}\n"})
        )

    def test_bump_and_a_member_manifest(self):
        changed = member("kit-core") + '[features]\nfast = []\n'
        self.assert_everything_runs(
            "kit-core/Cargo.toml changed", dict(BUMP, **{"crates/kit-core/Cargo.toml": changed})
        )

    def test_dependency_version_in_the_manifest(self):
        self.assert_everything_runs(
            "Cargo.toml changes more", dict(BUMP, **{"Cargo.toml": manifest("1.0.1", libc="0.3.0")})
        )

    def test_dependency_version_in_a_lockfile(self):
        lock = pbt_lock("1.0.1", libc=("libc", "0.2.1", "cc"))
        self.assert_everything_runs("pbt/Cargo.lock changes more", dict(BUMP, **{"pbt/Cargo.lock": lock}))

    def test_registry_crate_named_like_one_of_the_workspace(self):
        lock = pbt_lock("1.0.1").replace('"0.0.1"', '"1.0.1"')
        self.assert_everything_runs("pbt/Cargo.lock changes more", dict(BUMP, **{"pbt/Cargo.lock": lock}))

    def test_new_dependency(self):
        change = dict(
            BUMP,
            **{
                "Cargo.toml": manifest("1.0.1", extra='serde = "1.0.0"\n'),
                "Cargo.lock": root_lock("1.0.1", more=[("serde", "1.0.0", "dd")]),
            },
        )
        self.assert_everything_runs("Cargo.toml changes more", change)

    def test_value_that_only_changes_its_type(self):
        self.assert_everything_runs(
            "Cargo.toml changes more", dict(BUMP, **{"Cargo.toml": manifest("1.0.1", debug="true")})
        )

    def test_own_version_of_a_member_that_has_one(self):
        lock = root_lock("1.0.1").replace('"0.1.0"', '"0.2.0"')
        self.assert_everything_runs("Cargo.lock changes more", dict(BUMP, **{"Cargo.lock": lock}))

    def test_dependency_that_disagrees(self):
        self.assert_everything_runs(
            "util is at 1.0.0", dict(BUMP, **{"Cargo.toml": manifest("1.0.1", util="1.0.0")})
        )

    def test_lockfile_left_behind(self):
        change = {path: content for path, content in BUMP.items() if path != "pbt/Cargo.lock"}
        self.assert_everything_runs("pbt/Cargo.lock's kit-core is at 1.0.0", change)

    def test_changelog_only(self):
        self.assert_everything_runs(
            "the version is 1.0.0 on both sides", {"CHANGELOG.md": changelog("1.0.0") + "- More.\n"}
        )

    def test_no_changelog_section(self):
        status, out, err = self.run_script(dict(BUMP, **{"CHANGELOG.md": changelog("1.0.0")}))
        self.assertEqual(status, 3, err)
        lines = out.splitlines()
        self.assertEqual(lines[0], "version_only=true")
        self.assertEqual(len(lines), 2, out)
        self.assertTrue(lines[1].startswith("unreleasable=CHANGELOG.md has no section for 1.0.1"), out)
        self.assertIn("CHANGELOG.md has no section for 1.0.1", err)

    def test_deleted_file(self):
        self.assert_everything_runs("pbt/Cargo.lock was deleted", dict(BUMP, **{"pbt/Cargo.lock": None}))

    def test_mode_change(self):
        self.assert_everything_runs("CHANGELOG.md changed its mode", BUMP, executable=["CHANGELOG.md"])

    def test_retargeted_symlink(self):
        self.assert_everything_runs(
            "CHANGELOG.md changed its mode or is not a regular file",
            dict(BUMP, **{"CHANGELOG.md": Link("new.md")}),
            base={"CHANGELOG.md": Link("old.md")},
        )

    def test_dependency_named_like_a_member_but_elsewhere(self):
        other = 'other = { package = "kit-core", path = "vendor/kit-core", version = "%s" }\n'
        self.assert_everything_runs(
            "Cargo.toml changes more",
            dict(BUMP, **{"Cargo.toml": manifest("1.0.1", extra=other % "1.0.1")}),
            base={"Cargo.toml": manifest(extra=other % "1.0.0")},
        )

    def test_unreadable_lockfile(self):
        change = dict(BUMP, **{"pbt/Cargo.lock": "not toml ["})
        self.assert_everything_runs("pbt/Cargo.lock cannot be read", change)

    def test_unknown_commit(self):
        for commits in (["0" * 40], ["HEAD", "0" * 40], ["Cargo.toml"], ["HEAD", "Cargo.toml"]):
            with self.subTest(commits=commits):
                done = subprocess.run(
                    [sys.executable, SCRIPT] + commits,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    universal_newlines=True,
                    env=git_env(),
                )
                self.assertEqual((done.returncode, done.stdout), (2, ""), done.stderr)


class ChangelogSection(unittest.TestCase):
    """Which CHANGELOG.md headings `release.sh --check` takes for a version's section."""

    def check(self, version, text):
        with tempfile.TemporaryDirectory() as root:
            # release.sh reads the CHANGELOG.md two folders up from itself.
            for path, content in ((RELEASE, repo_file(RELEASE)), ("CHANGELOG.md", text.encode("utf-8"))):
                full = os.path.join(root, path)
                os.makedirs(os.path.dirname(full), exist_ok=True)
                with open(full, "wb") as handle:
                    handle.write(content)
            command = ["bash", os.path.join(root, RELEASE), "v" + version, "--check"]
            return subprocess.run(command, stderr=subprocess.PIPE).returncode

    def test_a_version_needs_its_own_section(self):
        cases = [
            ("0.3.0", "0.3.0-rc.1", 1),
            ("0.3.0", "0.3.0+1", 1),
            ("0.3.0", "0.3.0alpha", 1),
            ("0.3.0", "10.3.0", 1),
            ("0.3.0-rc.1", "0.3.0-rc.10", 1),
            ("0.3.0-rc.1", "0.3.0", 1),
            ("0.3.0-rc.1", "0.3.0-rc.1", 0),
            ("0.3.0+1", "0.3.0+1", 0),
            ("0.3.0+1", "0.3.01", 1),
        ]
        for version, heading, status in cases:
            with self.subTest(version=version, heading=heading):
                self.assertEqual(self.check(version, changelog(heading)), status)

    def test_heading_with_more_than_the_version(self):
        for heading in ("0.3.0 - 2026-01-02", "0.3.0 (2026-01-02)", "[0.3.0] - 2026-01-02", "v0.3.0: title"):
            with self.subTest(heading=heading):
                self.assertEqual(self.check("0.3.0", changelog(heading)), 0)

    def test_every_heading_of_this_changelog(self):
        text = repo_file("CHANGELOG.md").decode("utf-8")
        versions = re.findall(r"^## .*?(\d+\.\d+\.\d+[0-9A-Za-z.+-]*)", text, re.M)
        self.assertTrue(versions)
        for version in versions:
            with self.subTest(version=version):
                self.assertEqual(self.check(version, text), 0)


class ReleaseHook(unittest.TestCase):
    """release.toml's pre-release hook, run as cargo-release runs it: in the folder of a crate."""

    def run_hook(self, arrange=None, prev="1.0.0", new="1.0.0"):
        """Runs the hook in a clone at origin/master, after `arrange(root, env)`."""
        hook = tomllib.loads(repo_file("release.toml").decode("utf-8"))["pre-release-hook"]
        env = git_env()
        with tempfile.TemporaryDirectory() as root, tempfile.TemporaryDirectory() as origin:
            git(origin, env, "init", "-q", "--bare")
            git(root, env, "init", "-q")
            files = {
                RELEASE: repo_file(RELEASE),
                "CHANGELOG.md": changelog("1.0.1", "1.0.0"),
                "crates/kit-core/Cargo.toml": member("kit-core"),
            }
            commit(root, env, files)
            git(root, env, "remote", "add", "origin", origin)
            git(root, env, "push", "-q", "origin", "HEAD:master")
            if arrange:
                arrange(root, env)
            env.update(PREV_VERSION=prev, NEW_VERSION=new, WORKSPACE_ROOT=root)
            done = subprocess.run(
                hook,
                cwd=os.path.join(root, "crates", "kit-core"),
                stderr=subprocess.PIPE,
                universal_newlines=True,
                env=env,
            )
        return done.returncode, done.stderr

    def assert_refused(self, why, **case):
        status, err = self.run_hook(**case)
        self.assertEqual(status, 1, err)
        self.assertIn(why, err)

    def test_head_at_origin_master(self):
        status, err = self.run_hook()
        self.assertEqual(status, 0, err)

    def test_head_behind_origin_master(self):
        def behind(root, env):
            commit(root, env, {})
            git(root, env, "push", "-q", "origin", "HEAD:master")
            git(root, env, "reset", "-q", "--hard", "HEAD^")

        status, err = self.run_hook(behind)
        self.assertEqual(status, 0, err)

    def test_local_commit(self):
        self.assert_refused("HEAD is not on origin/master", arrange=lambda root, env: commit(root, env, {}))

    def test_no_origin_master(self):
        def forget(root, env):
            git(root, env, "update-ref", "-d", "refs/remotes/origin/master")

        self.assert_refused("HEAD is not on origin/master", arrange=forget)

    def test_version_change(self):
        self.assert_refused("Bump the version in a pull request", new="1.0.1")

    def test_version_without_a_changelog_section(self):
        self.assert_refused("CHANGELOG.md has no section for 2.0.0", prev="2.0.0", new="2.0.0")


class Detect(unittest.TestCase):
    """The shell of scope.yml's detection, run as GitHub runs it for a push to master or a pull
    request."""

    @contextlib.contextmanager
    def repo(self, script=None):
        """A repository holding BASE, with `script` standing in for ci/version_only.py."""
        env = git_env()
        with tempfile.TemporaryDirectory() as root:
            git(root, env, "init", "-q")
            files = dict(BASE, **{RELEASE: repo_file(RELEASE)})
            files["ci/version_only.py"] = script or repo_file("ci/version_only.py")
            yield root, env, commit(root, env, files)

    def run_step(self, root, env, **variables):
        """Runs the step at HEAD with `variables` set. Returns the exit status, outputs and log."""
        # The workflow ends with the shell, so all that follows `run: |` is it.
        run = repo_file(".github/workflows/scope.yml").decode("utf-8").split("run: |\n", 1)[1]
        head = git(root, env, "rev-parse", "HEAD")
        with tempfile.TemporaryDirectory() as runner:
            shell, output = os.path.join(runner, "run.sh"), os.path.join(runner, "output")
            with open(shell, "w") as handle:
                handle.write(textwrap.dedent(run))
            open(output, "w").close()
            done = subprocess.run(
                ["bash", "--noprofile", "--norc", "-eo", "pipefail", shell],
                cwd=root,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                universal_newlines=True,
                env=dict(env, RUNNER_TEMP=runner, GITHUB_OUTPUT=output, **variables),
            )
            self.assertEqual(git(root, env, "rev-parse", "HEAD"), head)
            with open(output) as handle:
                return done.returncode, handle.read(), done.stdout

    def detect(self, before, after, forced="false", script=None):
        """Commits each of `before` and `after` over BASE and pushes from the first to the second."""
        with self.repo(script) as (root, env, base):
            start = commit(root, env, before)
            git(root, env, "reset", "-q", "--hard", base)
            commit(root, env, after)
            git(root, env, "remote", "add", "origin", root)
            return self.run_step(root, env, GITHUB_EVENT_NAME="push", BEFORE=start, FORCED=forced)

    def pull_request(self, change, moved=None):
        """Commits `change` on a branch from BASE and merges it as GitHub does: the base, with
        `moved` committed to it since, is the first parent."""
        with self.repo() as (root, env, base):
            head = commit(root, env, change)
            git(root, env, "reset", "-q", "--hard", base)
            if moved:
                commit(root, env, moved)
            git(root, env, "merge", "-q", "--no-ff", "-m", "merge", head)
            return self.run_step(root, env, GITHUB_EVENT_NAME="pull_request")

    def test_version_only_pull_request(self):
        status, out, log = self.pull_request(BUMP)
        self.assertEqual((status, out), (0, "version_only=true\n"), log)

    def test_code_pull_request(self):
        status, out, log = self.pull_request({"crates/kit-core/src/lib.rs": "pub fn two() {}\n"})
        self.assertEqual((status, out), (0, "version_only=false\n"), log)

    def test_version_only_pull_request_whose_base_moved(self):
        status, out, log = self.pull_request(BUMP, moved={"crates/kit-core/src/lib.rs": "pub fn two() {}\n"})
        self.assertEqual((status, out), (0, "version_only=true\n"), log)

    def test_pull_request_head_that_is_not_a_merge(self):
        # Its parent differs by the version alone, so only the check for a merge refuses it.
        with self.repo() as (root, env, _):
            commit(root, env, BUMP)
            status, out, log = self.run_step(root, env, GITHUB_EVENT_NAME="pull_request")
        self.assertEqual((status, out), (0, ""), log)
        self.assertIn("HEAD is not a merge commit", log)

    def test_version_only_push(self):
        status, out, log = self.detect({}, BUMP)
        self.assertEqual((status, out), (0, "version_only=true\n"), log)

    def test_code_push(self):
        status, out, log = self.detect({}, {"crates/kit-core/src/lib.rs": "pub fn two() {}\n"})
        self.assertEqual((status, out), (0, "version_only=false\n"), log)

    def test_forced_push_back_over_a_version_bump(self):
        # The two commits differ by the version alone, so only `forced` tells them from a bump.
        for forced in ("true", ""):
            with self.subTest(forced=forced):
                status, out, log = self.detect(BUMP, {}, forced=forced)
                self.assertEqual((status, out), (0, ""), log)
                self.assertIn("every job runs", log)

    def test_failing_script(self):
        status, out, log = self.detect({}, BUMP, script="raise SystemExit(1)\n")
        self.assertEqual((status, out), (1, ""), log)

    def test_push_that_rewrites_the_script(self):
        # Only the base's script can refuse this one: the pushed one says yes to everything.
        status, out, log = self.detect({}, {"ci/version_only.py": 'print("version_only=true")\n'})
        self.assertEqual((status, out), (0, "version_only=false\n"), log)

    def test_unreleasable_bump(self):
        # The script exits 3, which must not fail the step: the package job reports it.
        status, out, log = self.detect({}, dict(BUMP, **{"CHANGELOG.md": changelog("1.0.0")}))
        self.assertEqual(status, 0, log)
        self.assertRegex(out, r"\Aversion_only=true\nunreleasable=CHANGELOG\.md has no section.*\n\Z")


if __name__ == "__main__":
    unittest.main()
