"""Evaluate BEVFusion using its official nuScenes bbox evaluation."""
import argparse
import os
import subprocess
import sys

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--bevfusion-root", required=True)
    p.add_argument("--config", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--output", default=None)
    p.add_argument("--launcher", default="none", choices=["none", "pytorch"])
    a = p.parse_args()

    root = os.path.abspath(a.bevfusion_root)
    config = a.config if os.path.isabs(a.config) else os.path.join(root, a.config)
    checkpoint = os.path.abspath(a.checkpoint)
    test_script = os.path.join(root, "tools", "test.py")
    for path in (root, config, checkpoint, test_script):
        if not os.path.exists(path):
            raise FileNotFoundError(path)

    command = [sys.executable, test_script, config, checkpoint,
               "--eval", "bbox", "--launcher", a.launcher]
    if a.output:
        output = os.path.abspath(a.output)
        os.makedirs(os.path.dirname(output), exist_ok=True)
        command.extend(["--out", output])
    print("Running:", " ".join(command))
    subprocess.run(command, cwd=root, check=True)

if __name__ == "__main__":
    main()
