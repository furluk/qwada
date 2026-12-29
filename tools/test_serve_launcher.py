"""`qwada serve` hands the Python server what was typed, with only a leading MODEL.basalt turned into --model.

    QWADA_BIN=bin/qwada python3 -m unittest tools.test_serve_launcher
"""
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ENGINE = Path(os.environ.get("QWADA_BIN", ROOT / "bin" / "qwada")).resolve()


@unittest.skipUnless(ENGINE.is_file(), "build bin/qwada first")
class ServeLauncher(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = Path(self.tmp.name).resolve()
        self.dir = d
        (d / "m.basalt").write_text("")
        (d / "c.json").write_text("{}")
        self.out = d / "argv.txt"
        stub = d / "python"                            # records its arguments, one per line
        stub.write_text(f'#!/bin/sh\nprintf "%s\\n" "$@" > "{self.out}"\n')
        stub.chmod(0o755)
        self.stub = stub

    def tearDown(self):
        self.tmp.cleanup()

    def served(self, *args: str) -> list[str]:
        r = subprocess.run([str(ENGINE), "serve", *args, "--python", str(self.stub)], capture_output=True, text=True, cwd=self.dir)
        self.assertEqual(r.returncode, 0, r.stderr)
        argv = self.out.read_text().splitlines()
        self.assertEqual(argv[:2], ["-m", "serve.server"])
        self.assertEqual(argv[2], "--engine-bin")
        return argv[4:]

    def test_option_values_pass_through(self):
        self.assertEqual(self.served("--config", "c.json", "--parallel", "4"), ["--config", str(self.dir / "c.json"), "--parallel", "4"])

    def test_first_bare_argument_is_the_model(self):
        self.assertEqual(self.served("m.basalt", "--parallel", "4"), ["--model", str(self.dir / "m.basalt"), "--parallel", "4"])

    def test_explicit_model_without_config_is_a_path(self):
        self.assertEqual(self.served("--model", "m.basalt"), ["--model", str(self.dir / "m.basalt")])
        self.assertEqual(self.served("--model=m.basalt"), [f"--model={self.dir / 'm.basalt'}"])

    def test_model_with_config_is_a_name(self):
        self.assertEqual(self.served("--config", "c.json", "--model", "Second"),
                         ["--config", str(self.dir / "c.json"), "--model", "Second"])
        self.assertEqual(self.served("--model=Second", "--config=c.json"),
                         ["--model=Second", "--config", str(self.dir / "c.json")])

    def test_later_bare_word_is_not_a_model(self):
        self.assertEqual(self.served("--max-context", "4096", "--parallel", "4", "--config", "c.json"),
                         ["--max-context", "4096", "--parallel", "4", "--config", str(self.dir / "c.json")])

    def test_setup_gets_its_flags_and_the_folder_it_was_typed_in(self):
        r = subprocess.run([str(ENGINE), "setup", "--slots", "2", "--python", str(self.stub)], capture_output=True, text=True, cwd=self.dir)
        self.assertEqual(r.returncode, 0, r.stderr)
        argv = self.out.read_text().splitlines()
        self.assertEqual(argv[:3], ["-m", "serve.setup", "--engine-bin"])
        self.assertEqual(argv[4:], ["--base", str(self.dir), "--slots", "2"])


if __name__ == "__main__":
    unittest.main()
