#!/usr/bin/env python3
"""Each rule of rules.py, run on a throwaway repository: a planted violation and a clean case."""

import copy
import json
import os
import subprocess
import sys
import tempfile
import unittest

SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rules.py")
EN_DASH, EM_DASH = chr(0x2013), chr(0x2014)
CONFIG = {
    "lockfiles": {
        "why": "test",
        "name": "Cargo.lock",
        "refused": ["tokio", "futures"],
        "exempt": [],
    },
    "file_size": {"why": "test", "suffix": ".rs", "max_lines": 10, "over": {}},
    "text": {
        "why": "test",
        "banned_chars": [EN_DASH, EM_DASH],
        "source_suffix": ".rs",
        "banned_markers": ["todo!", "unimplemented!", "TODO", "FIXME"],
    },
}
CLEAN = {
    "Cargo.lock": '[[package]]\nname = "libc"\n',
    "lib.rs": "fn main() {}\n",
}


def rust(lines):
    return "//\n" * lines


class Rules(unittest.TestCase):
    def run_rules(
        self, files=(), exempt=(), over=None, config=None, track=True, git=True, delete=()
    ):
        """Writes the clean tree plus `files` (None leaves one out) and runs the script on it.

        The paths in `delete` are removed after git has them, so they stay tracked.
        """
        rules = copy.deepcopy(CONFIG)
        rules["lockfiles"]["exempt"] = list(exempt)
        rules["file_size"]["over"] = over or {}
        tree = dict(CLEAN)
        tree.update(files)
        # A hook's GIT_DIR would point git at the real repository.
        env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
        with tempfile.TemporaryDirectory() as root, tempfile.TemporaryDirectory() as outside:
            for path, content in tree.items():
                if content is None:
                    continue
                full = os.path.join(root, path)
                os.makedirs(os.path.dirname(full), exist_ok=True)
                with open(full, "wb") as handle:
                    handle.write(content if isinstance(content, bytes) else content.encode("utf-8"))
            if git:
                subprocess.run(["git", "init", "-q", root], check=True, env=env)
                if track:
                    subprocess.run(["git", "-C", root, "add", "-A", "-f"], check=True, env=env)
            for path in delete:
                os.remove(os.path.join(root, path))
            config_path = os.path.join(outside, "rules.json")
            if config != "absent":
                with open(config_path, "w", encoding="utf-8") as handle:
                    handle.write(config if config is not None else json.dumps(rules))
            done = subprocess.run(
                [sys.executable, SCRIPT, "--root", root, "--config", config_path],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                universal_newlines=True,
                env=env,
            )
        return done.returncode, done.stdout, done.stderr

    def assert_clean(self, **case):
        status, out, err = self.run_rules(**case)
        self.assertEqual((status, out, err), (0, "", ""))

    def assert_caught(self, *expected, **case):
        """Exactly these violations, each given as (start of the line, words it must hold)."""
        status, out, err = self.run_rules(**case)
        self.assertEqual((status, err), (1, ""), out)
        lines = out.splitlines()
        self.assertEqual(len(lines), len(expected), out)
        for line, (start, words) in zip(lines, expected):
            self.assertTrue(line.startswith(start), out)
            self.assertIn(words, line)

    def assert_cannot_run(self, words, **case):
        status, out, err = self.run_rules(**case)
        self.assertEqual((status, out), (2, ""), err)
        self.assertIn(words, err)

    def test_clean_tree_passes(self):
        self.assert_clean()

    def test_async_runtime_in_a_lockfile(self):
        lock = '[[package]]\nname = "tokio"\n'
        self.assert_caught(("Cargo.lock:2:", "tokio"), files={"Cargo.lock": lock})

    def test_new_lockfile_is_covered(self):
        lock = '[[package]]\nname = "futures"\n'
        self.assert_caught(("new/deep/Cargo.lock:2:", "futures"), files={"new/deep/Cargo.lock": lock})

    def test_exempt_lockfile_and_other_crate_names_pass(self):
        self.assert_clean(
            files={
                "bench/Cargo.lock": '[[package]]\nname = "tokio"\n',
                "Cargo.lock": '[[package]]\nname = "futures-core"\n',
            },
            exempt=["bench/Cargo.lock"],
        )

    def test_exempt_lockfile_that_is_gone(self):
        self.assert_caught(
            ("", "gone/Cargo.lock no longer exists"), exempt=["gone/Cargo.lock"]
        )

    def test_unreadable_lockfile(self):
        self.assert_caught(("Cargo.lock:1:", "no package names"), files={"Cargo.lock": "junk\n"})

    def test_file_at_the_limit_passes(self):
        self.assert_clean(files={"a.rs": rust(10)})

    def test_file_over_the_limit(self):
        self.assert_caught(("a.rs:11:", "11 lines"), files={"a.rs": rust(11)})

    def test_last_line_without_a_newline_counts(self):
        self.assert_caught(("a.rs:11:", "11 lines"), files={"a.rs": rust(10) + "//"})

    def test_long_file_that_is_not_rust_passes(self):
        self.assert_clean(files={"a.md": rust(11)})

    def test_listed_file_at_or_below_its_count_passes(self):
        self.assert_clean(files={"a.rs": rust(15), "b.rs": rust(12)}, over={"a.rs": 15, "b.rs": 15})

    def test_listed_file_that_grew(self):
        self.assert_caught(
            ("a.rs:16:", "grew from 15 to 16"), files={"a.rs": rust(16)}, over={"a.rs": 15}
        )

    def test_listed_file_back_under_the_limit(self):
        self.assert_caught(
            ("a.rs:1:", "back under the limit"), files={"a.rs": rust(10)}, over={"a.rs": 15}
        )

    def test_listed_file_that_is_gone(self):
        self.assert_caught(("", "a.rs no longer exists"), over={"a.rs": 15})

    def test_listed_file_deleted_but_still_tracked(self):
        self.assert_caught(
            ("", "a.rs no longer exists"),
            files={"a.rs": rust(15)},
            over={"a.rs": 15},
            delete=["a.rs"],
        )

    def test_dashes(self):
        self.assert_caught(
            ("doc.md:1:", "U+2013"),
            ("doc.md:2:", "U+2014"),
            files={"doc.md": "a %s b\nc %s d\n" % (EN_DASH, EM_DASH)},
        )

    def test_hyphen_passes_and_binary_files_are_skipped(self):
        self.assert_clean(files={"doc.md": "a - b -- c\n", "a.png": b"\x89PNG\0" + EM_DASH.encode()})

    def test_markers_in_rust(self):
        markers = ["todo!()", "unimplemented!()", "// TODO", "// FIXME", "// TODO: x", "todo!("]
        self.assert_caught(
            ("a.rs:1:", "todo!"),
            ("a.rs:2:", "unimplemented!"),
            ("a.rs:3:", "TODO"),
            ("a.rs:4:", "FIXME"),
            ("a.rs:5:", "TODO"),
            ("a.rs:6:", "todo!"),
            files={"a.rs": "\n".join(markers) + "\n"},
        )

    def test_longer_words_that_hold_a_marker_pass(self):
        self.assert_clean(files={"a.rs": "// AUTODOC and PROTODOC\n"})

    def test_markers_outside_rust_pass(self):
        self.assert_clean(files={"notes.md": "TODO and todo!() and FIXME\n"})

    def test_text_that_is_not_utf8(self):
        self.assert_caught(("doc.md:2:", "not UTF-8"), files={"doc.md": b"ok\n\x97\n"})

    def test_untracked_files_are_not_checked(self):
        # Nothing is tracked, so the tree with its violation must not pass as clean.
        self.assert_cannot_run("no tracked file", files={"a.md": EM_DASH}, track=False)

    def test_outside_a_repository(self):
        self.assert_cannot_run("cannot list tracked files", git=False)

    def test_one_run_reports_every_rule(self):
        self.assert_caught(
            ("Cargo.lock:2:", "tokio"),
            ("a.rs:11:", "11 lines"),
            ("doc.md:1:", "U+2014"),
            files={
                "Cargo.lock": '[[package]]\nname = "tokio"\n',
                "a.rs": rust(11),
                "doc.md": EM_DASH,
            },
        )

    def test_broken_config(self):
        def edited(section, key, value):
            rules = copy.deepcopy(CONFIG)
            if value is None:
                del rules[section][key]
            else:
                rules[section][key] = value
            return json.dumps(rules)

        cases = {
            "absent": "No such file",
            "": "Expecting value",
            "{": "Expecting",
            "[]": "exactly the keys",
            "{}": "exactly the keys",
            '{"text": 1, "text": 2}': "duplicate key text",
            edited("file_size", "max_lines", None): "exactly the keys",
            edited("file_size", "max_line", 5): "exactly the keys",
            edited("file_size", "max_lines", "10"): "file_size.max_lines",
            edited("file_size", "max_lines", True): "file_size.max_lines",
            edited("file_size", "over", {"a.rs": "15"}): "file_size.over",
            edited("lockfiles", "refused", []): "lockfiles.refused",
            edited("text", "banned_markers", [""]): "text.banned_markers",
            edited("file_size", "suffix", ".rss"): "no tracked file ends in .rss",
            edited("text", "source_suffix", ".rz"): "no tracked file ends in .rz",
            edited("lockfiles", "name", "Cargo.lok"): "no tracked file is named",
        }
        for config, words in cases.items():
            with self.subTest(config=config):
                self.assert_cannot_run(words, config=config)


if __name__ == "__main__":
    unittest.main()
