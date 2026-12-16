import contextlib
import io
import json
import os
import tempfile
import unittest

from episodecheck.cli import main
from episodecheck.model import load_path
from tests.helpers import load_examples


class CliTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.path = os.path.join(cls.tmp.name, "episodes.jsonl")
        with open(cls.path, "w") as f:
            for ep in load_examples().make():
                f.write(json.dumps(ep) + "\n")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def run_cli(self, *args):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = main(list(args))
        return code, out.getvalue(), err.getvalue()

    def test_examples_get_the_expected_verdicts(self):
        code, out, _ = self.run_cli("scan", self.path, "--format", "json")
        self.assertEqual(code, 0)
        v = {e["episode"]: e["verdict"] for e in json.loads(out)["episodes"]}
        expected = {"ep-002": "ok", "ep-005": "trim", "ep-008": "fix", "ep-011": "fix",
                    "ep-014": "trim", "ep-017": "fix", "ep-020": "reject", "ep-023": "trim",
                    "ep-026": "reject"}
        for k, want in expected.items():
            self.assertEqual(v[k], want, k)
        others = [e for e in v if e not in expected]
        self.assertTrue(all(v[e] == "ok" for e in others))

    def test_strict_exit_code(self):
        code, _, _ = self.run_cli("scan", self.path, "--strict")
        self.assertEqual(code, 2)

    def test_markdown(self):
        _, out, _ = self.run_cli("scan", self.path, "--format", "md")
        self.assertIn("| ep-008 | cam_left_wrist vs cam_head | +45.0 ms", out)

    def test_fleet_and_compare(self):
        code, out, _ = self.run_cli("fleet", self.path, "--by", "policy", "--compare", "policy=v11,v12",
                                    "--format", "json")
        data = json.loads(out)
        self.assertEqual(len(data["groups"]), 2)
        self.assertLess(data["comparison"]["p_value"], 0.05)
        _, text, _ = self.run_cli("fleet", self.path)
        self.assertIn("Why people took over", text)

    def test_clips(self):
        out_path = os.path.join(self.tmp.name, "clips.jsonl")
        code, _, err = self.run_cli("clips", self.path, "--out", out_path)
        self.assertEqual(code, 0)
        with open(out_path) as f:
            clips = [json.loads(line) for line in f]
        self.assertTrue(clips)
        self.assertNotIn("ep-020", {c["episode"] for c in clips})
        self.assertIn("clips from", err)

    def test_csv_input(self):
        path = os.path.join(self.tmp.name, "one.csv")
        with open(path, "w") as f:
            f.write("episode,stream,t_ms\n")
            for k in range(300):
                f.write(f"x,cam_a,{k * 1000 / 30:.1f}\n")
                if k != 150:
                    f.write(f"x,cam_b,{k * 1000 / 30 + 2:.1f}\n")
        eps = load_path(path)
        self.assertEqual(len(eps), 1)
        code, out, _ = self.run_cli("scan", path)
        self.assertIn("cam_b dropped 1 frames", out)

    def test_no_episodes(self):
        empty = os.path.join(self.tmp.name, "empty")
        os.makedirs(empty, exist_ok=True)
        code, _, err = self.run_cli("scan", empty)
        self.assertEqual(code, 1)
        self.assertIn("no episodes", err)


if __name__ == "__main__":
    unittest.main()
