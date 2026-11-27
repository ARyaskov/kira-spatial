"""Build the CLI or run its tests against the four adjacent library checkouts."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import tomllib


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true", help="Use cached Cargo dependencies.")
    parser.add_argument("--run", nargs=argparse.REMAINDER, help="Run the CLI with these arguments.")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    siblings = {
        "kira-spatial-core": root.parent / "kira-spatial-core",
        "kira-spatial-field": root.parent / "kira-spatial-field",
        "kira-spatial-io": root.parent / "kira-spatial-io",
        "kira-spatial-3d": root.parent / "kira-spatial-3d" / "crates" / "kira-spatial-3d",
    }
    for name, repository in siblings.items():
        if not (repository / "Cargo.toml").is_file():
            parser.error(f"{name} checkout is missing at {repository}")
        revision = subprocess.check_output(
            ["git", "-C", str(repository), "rev-parse", "--short", "HEAD"], text=True
        ).strip()
        print(f"{name}: {revision}", flush=True)

    with tempfile.TemporaryDirectory(prefix="kira-spatial-local-") as scratch:
        workspace = Path(scratch)
        for name in ["Cargo.toml", "Cargo.lock", "build.rs"]:
            shutil.copyfile(root / name, workspace / name)
        for name in ["src", "tests"]:
            shutil.copytree(root / name, workspace / name)
        config = workspace / "local-crates.toml"
        patches = "\n".join(
            f"{name} = {{ path = {json.dumps(str(path))} }}" for name, path in siblings.items()
        )
        config.write_text(f"[patch.crates-io]\n{patches}\n", encoding="utf-8")

        environment = os.environ.copy()
        environment["KIRA_SPATIAL_LOCAL_CRATES"] = "1"
        environment.setdefault("CARGO_TARGET_DIR", str(root / "target" / "local-crates"))
        cargo = ["cargo", "+1.100.0"]
        options = ["--config", str(config), "--manifest-path", str(workspace / "Cargo.toml")]
        if args.offline:
            options.append("--offline")

        # Resolve relative inputs and outputs from the caller's directory.
        if args.run is None:
            command = [*cargo, "test", *options, "--", "--include-ignored"]
            result = subprocess.run(command, cwd=workspace, env=environment)
        else:
            command = [*cargo, "update", "--workspace", *options]
            result = subprocess.run(command, cwd=workspace, env=environment)
        if result.returncode:
            raise SystemExit(result.returncode)

        packages = tomllib.loads((workspace / "Cargo.lock").read_text(encoding="utf-8"))["package"]
        local_packages = {item["name"] for item in packages if "source" not in item}
        if missing := siblings.keys() - local_packages:
            raise SystemExit(f"Cargo did not use all four path patches: {', '.join(sorted(missing))}")

        if args.run is not None:
            command = [*cargo, "run", "--locked", *options, "--", *args.run]
            raise SystemExit(subprocess.run(command, env=environment).returncode)



if __name__ == "__main__":
    main()
