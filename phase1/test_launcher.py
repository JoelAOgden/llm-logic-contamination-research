"""Exercise the Ubuntu launcher in a disposable folder without a GPU or network."""
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from .train import select_device


class LauncherTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "pilot"
        self.root.mkdir()
        self.env = dict(os.environ, HOME=str(Path(temp.name) / "home"),
                        PATH=f"{self.root}:{os.environ['PATH']}",
                        PYTHONPATH="", ROCR_VISIBLE_DEVICES="0,1")
        self.launcher = self.root / "overnight.sh"
        script = (Path(__file__).resolve().parents[1] / "overnight.sh").read_text()
        # Simulate host-only interfaces. Exercise the real package checks and CLI forwarding.
        self.launcher.write_text(script.replace("/dev/kfd", "./kfd")
                                 .replace("/usr/bin/python3", "./make-venv"))
        (self.root / "kfd").touch()
        self.tool("uname", 'if [ "$1" = -s ]; then echo Linux; else echo x86_64; fi')
        self.tool("flock", "exit 0")
        self.tool("make-venv", 'mkdir -p "$3/bin" && cp ./interpreter "$3/bin/python"')
        self.tool("interpreter", f'exec {shlex.quote(sys.executable)} -S "$@"')
        self.tool(".pilot-rocm/bin/python", "exit 93")
        (self.root / ".pilot-rocm/.ready").touch()
        (self.root / "pip.py").write_text("import sys\nprint('pip', *sys.argv[1:])\n")
        (self.root / "torch.py").write_text("""
import os
from types import SimpleNamespace
assert os.environ["ROCR_VISIBLE_DEVICES"] == "0"
__version__ = "2.8.0+rocm6.4"
version = SimpleNamespace(hip="6.4.43483")
cuda = SimpleNamespace(device_count=lambda: int(os.getenv("VISIBLE", "1")),
                       get_device_properties=lambda _: SimpleNamespace(name="7900 XTX", gcnArchName="gfx1100"),
                       get_device_name=lambda _: "Radeon RX 7900 XTX")
class Probe:
    def __mul__(self, factor):
        assert factor == 7
        return self
    def tolist(self):
        if os.getenv("BAD_KERNEL"):
            raise RuntimeError("HIP error: invalid device function")
        return [0, 7, 14]
def arange(n, device):
    assert n == 3 and device == 0
    return Probe()
""")
        (self.root / "numpy.py").write_text('__version__ = "1.26.4"')
        (self.root / "phase1").mkdir()
        (self.root / "phase1/train.py").write_text("""
import sys
def select_device():
    return 0
if __name__ == "__main__":
    print("train", *sys.argv[1:])
""")

    def tool(self, name, body):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("#!/bin/sh\n" + body + "\n")
        path.chmod(0o755)

    def installed(self, name, version):
        folder = self.root / f"{name}-{version}.dist-info"
        folder.mkdir()
        (folder / "METADATA").write_text(f"Name: {name}\nVersion: {version}\n")

    def launch(self, *args, check=True):
        return subprocess.run(["bash", str(self.launcher), *args], cwd=self.root.parent,
                              env=self.env, text=True, capture_output=True, check=check)

    def test_working_install_is_reused_without_pip(self):
        self.tool(".pilot-rocm64/bin/python", (self.root / "interpreter").read_text())
        (self.root / "make-venv").unlink()
        self.installed("torch", "2.8.0+rocm6.4")
        self.installed("numpy", "1.26.4")
        output = self.launch("--smoke").stdout
        self.assertNotIn("pip install", output)
        self.assertIn("7900 XTX", output)
        self.assertIn("train --smoke", output)
        self.assertIn("train --continue", self.launch("--continue").stdout)

    def test_fresh_install_has_correct_pins(self):
        output = self.launch().stdout
        self.assertIn("pip install torch==2.8.0+rocm6.4 --index-url https://download.pytorch.org/whl/rocm6.4", output)
        self.assertIn("pip install numpy==1.26.4", output)
        self.assertNotIn("triton", output)

    def test_space_in_parent_uses_separate_environment_without_moving_data(self):
        self.tool(".pilot-rocm64/bin/python", "exit 94")
        old = self.root
        self.root = old.parent / "reduced batching" / "pilot"
        self.root.parent.mkdir()
        old.rename(self.root)
        self.launcher = self.root / "overnight.sh"
        self.env["PATH"] = f"{self.root}:{os.environ['PATH']}"
        marker = self.root / "pilot_runs" / "batch_256" / "marker"
        marker.parent.mkdir(parents=True)
        marker.write_text("existing")
        result = self.launch("--smoke")
        self.assertIn("train --smoke", result.stdout)
        env = Path(self.env["HOME"]) / ".local/share/llm-logic-contamination-research/rocm64"
        self.assertTrue((env / "bin/python").is_file())
        self.assertNotIn(" ", str(env))
        self.assertEqual(marker.read_text(), "existing")
        self.assertIn("exit 94", (self.root / ".pilot-rocm64/bin/python").read_text())
        (self.root / "make-venv").unlink()
        self.assertIn("train", self.launch().stdout)

    def test_bad_kernel_stops_before_training(self):
        self.env["BAD_KERNEL"] = "yes"
        result = self.launch(check=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("gfx1100", result.stderr)
        self.assertIn("invalid device function", result.stderr)
        self.assertNotIn("train", result.stdout)
        self.assertIn("train --status", self.launch("--status").stdout)

    def test_only_numpy_missing(self):
        self.installed("torch", "2.8.0+rocm6.4")
        output = self.launch("--status").stdout
        self.assertNotIn("pip install torch", output)
        self.assertIn("pip install numpy==1.26.4", output)
        self.assertIn("train --status", output)

    def test_multiple_visible_devices_stop_launch(self):
        self.env["VISIBLE"] = "2"
        result = self.launch(check=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("only the RX 7900 XTX", result.stderr)
        self.assertNotIn("train", result.stdout)

    @patch("phase1.train.torch")
    def test_integrated_gpu_alone_cannot_train(self, torch):
        torch.version.hip = "6.4.43483"
        torch.cuda.device_count.return_value = 1
        torch.cuda.get_device_name.return_value = "AMD Radeon Graphics"
        with self.assertRaisesRegex(SystemExit, "7900 XTX"):
            select_device()
        torch.cuda.set_device.assert_not_called()
