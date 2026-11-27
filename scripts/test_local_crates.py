"""Build the CLI or run its tests against the four adjacent library checkouts."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import tomllib


def source_revision(package: Path) -> dict[str, str]:
    def git(*args: str) -> bytes:
        return subprocess.check_output(["git", "-C", str(package), *args])

    revision = git("rev-parse", "HEAD").decode().strip()
    # Hash the package's actual source files, including working-tree edits.
    tracked = git("ls-files", "-z", "--cached", "--others", "--exclude-standard",
                  "--", "Cargo.toml", "build.rs", "src").split(b"\0")
    digest = hashlib.sha256()
    for name in sorted(set(tracked) - {b""}):
        path = package / os.fsdecode(name)
        digest.update(len(name).to_bytes(8, "little"))
        digest.update(name)
        if path.is_file():
            digest.update(b"1")
            digest.update(hashlib.sha256(path.read_bytes()).digest())
        else:
            digest.update(b"0")
    repository = Path(os.fsdecode(git("rev-parse", "--show-toplevel").strip()))
    if repository != package:
        digest.update(hashlib.sha256((repository / "Cargo.toml").read_bytes()).digest())
    return {"git_revision": revision, "source_sha256": digest.hexdigest()}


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
    revisions = {}
    for name, repository in siblings.items():
        if not (repository / "Cargo.toml").is_file():
            parser.error(f"{name} checkout is missing at {repository}")
        revisions[name] = source_revision(repository)
        print(f"{name}: {revisions[name]['git_revision'][:7]}", flush=True)


    with tempfile.TemporaryDirectory(prefix="kira-spatial-local-") as scratch:
        workspace = Path(scratch)
        for name in ["Cargo.toml", "Cargo.lock", "build.rs"]:
            shutil.copyfile(root / name, workspace / name)
        for name in ["src", "tests"]:
            shutil.copytree(root / name, workspace / name)
        (workspace / "vendor").mkdir()
        shutil.copyfile(root / "vendor" / "revisions.json", workspace / "vendor" / "revisions.json")
        manifest = workspace / "Cargo.toml"
        contents = manifest.read_text(encoding="utf-8")
        for name, path in siblings.items():
            contents = contents.replace(json.dumps(f"vendor/{name}"), json.dumps(str(path)))
        manifest.write_text(contents, encoding="utf-8")

        environment = os.environ.copy()
        environment["KIRA_SPATIAL_LIBRARY_REVISIONS"] = json.dumps(revisions, sort_keys=True)
        environment.setdefault("CARGO_TARGET_DIR", str(root / "target" / "local-crates"))
        cargo = ["cargo", "+1.100.0"]
        options = ["--manifest-path", str(manifest)]
        if args.offline:
            options.append("--offline")

        # Resolve relative inputs and outputs from the caller's directory.
        if args.run is None:
            command = [*cargo, "test", *options]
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
