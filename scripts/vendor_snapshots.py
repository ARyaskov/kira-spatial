"""Refresh or verify pinned first-party runtime sources used by the CLI."""

import argparse
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
import tarfile
import tomllib


ROOT = Path(__file__).resolve().parents[1]
PACKAGES = {
    "kira-spatial-io": "",
    "kira-spatial-core": "",
    "kira-spatial-field": "",
    "kira-spatial-3d": "crates/kira-spatial-3d",
}
SECTION = re.compile(r"^\s*\[{1,2}([\w.\-][^\[\]]*)\]{1,2}\s*(?:#.*)?$")
WORKSPACE_VALUE = re.compile(
    r"^\s*([\w-]+)(?:\.workspace\s*=\s*true|\s*=\s*\{\s*workspace\s*=\s*true\s*\})\s*$"
)
FULL_REVISION = re.compile(r"[0-9a-f]{40}")


def git(repository: Path, *args: str) -> bytes:
    return subprocess.check_output(["git", "-C", str(repository), *args])


def toml_value(value: object) -> str:
    if isinstance(value, dict):
        return "{ " + ", ".join(f"{key} = {toml_value(item)}" for key, item in value.items()) + " }"
    if isinstance(value, list):
        return "[" + ", ".join(toml_value(item) for item in value) + "]"
    return json.dumps(value, ensure_ascii=False)


def runtime_manifest(source: bytes, workspace: dict) -> bytes:
    original = tomllib.loads(source.decode())
    lines = []
    section = ""
    for line in source.decode().splitlines():
        heading = SECTION.fullmatch(line)
        if heading:
            section = heading[1]
        if any(part in {"dev-dependencies", "bench", "example", "test"} for part in section.split(".")):
            continue

        inherited = WORKSPACE_VALUE.fullmatch(line)
        if inherited:
            key = inherited[1]
            line = f"{key} = {toml_value(workspace[section][key])}"
        if section == "dependencies" and line.startswith("kira-spatial-field = "):
            upstream = original["dependencies"]["kira-spatial-field"]
            dependency = {
                "path": "../kira-spatial-field",
                **{key: value for key, value in upstream.items() if key not in {"version", "path"}},
            }
            line = "kira-spatial-field = " + toml_value(dependency)
        lines.append(line)
    manifest = "\n".join(lines).strip() + "\n"
    tomllib.loads(manifest)
    return manifest.encode()


def from_revision(repository: Path, name: str, revision: str) -> dict[str, bytes]:
    prefix = PACKAGES[name]
    package_paths = [f"{prefix}/{part}" if prefix else part for part in ("Cargo.toml", "README.md", "src")]
    paths = [*package_paths, "LICENSE"]
    if prefix:
        paths.append("Cargo.toml")
    build_path = f"{prefix}/build.rs" if prefix else "build.rs"
    if git(repository, "ls-tree", revision, "--", build_path):
        paths.append(build_path)
    archive = git(repository, "archive", "--format=tar", revision, "--", *paths)
    workspace = {}
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:") as files:
        content = {}
        for member in files:
            if member.isdir():
                continue
            if not member.isfile():
                raise ValueError(f"{name}: unsupported tracked entry {member.name}")
            relative = PurePosixPath(member.name)
            if prefix and relative.is_relative_to(prefix):
                relative = relative.relative_to(prefix)
            elif prefix and member.name == "Cargo.toml":
                workspace = tomllib.loads(files.extractfile(member).read().decode())["workspace"]
                continue
            content[relative.as_posix()] = files.extractfile(member).read()
    content["Cargo.toml"] = runtime_manifest(content["Cargo.toml"], workspace)
    return content


def bundled(directory: Path) -> dict[str, bytes]:
    files = {}
    for path in directory.rglob("*"):
        if path.is_symlink():
            raise ValueError(f"unsupported symlink {path}")
        if path.is_file():
            files[path.relative_to(directory).as_posix()] = path.read_bytes()
    return files


def fingerprint(files: dict[str, bytes]) -> str:
    sha = hashlib.sha256()
    for name, contents in sorted(files.items()):
        path = name.encode()
        sha.update(len(path).to_bytes(8, "little"))
        sha.update(path)
        sha.update(hashlib.sha256(contents).digest())
    return sha.hexdigest()


def update(directory: Path, existing: dict[str, bytes], generated: dict[str, bytes]) -> None:
    for name in existing.keys() - generated.keys():
        (directory / name).unlink()
    for name, contents in generated.items():
        if existing.get(name) == contents:
            continue
        path = directory / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(contents)


def validate_revisions(revisions: dict) -> None:
    if revisions.keys() != PACKAGES.keys() or any(
        not isinstance(revision, str) or not FULL_REVISION.fullmatch(revision)
        for revision in revisions.values()
    ):
        raise ValueError("vendor/revisions.json must contain a full Git commit ID for each package")


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8", newline="\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("check", "check-upstream", "refresh"))
    parser.add_argument("--upstream-root", type=Path, default=ROOT.parent)
    parser.add_argument("--pin", action="append", default=[], metavar="NAME=REF")
    args = parser.parse_args()

    vendor = ROOT / "vendor"
    pins_path = vendor / "revisions.json"
    hashes_path = vendor / "snapshots.json"
    pins = json.loads(pins_path.read_text(encoding="utf-8"))
    validate_revisions(pins)
    for override in args.pin:
        name, separator, ref = override.partition("=")
        if args.mode != "refresh" or not separator or not ref or name not in PACKAGES:
            parser.error("--pin NAME=REF is accepted in refresh mode for a known package")
        pins[name] = git(
            args.upstream_root / name, "rev-parse", "--verify", "--end-of-options", f"{ref}^{{commit}}"
        ).decode().strip()
    validate_revisions(pins)

    actual_files = {name: bundled(vendor / name) for name in PACKAGES}
    files = actual_files
    if args.mode != "check":
        files = {
            name: from_revision(args.upstream_root / name, name, pins[name])
            for name in PACKAGES
        }

    expected = {
        name: {"revision": pins[name], "sha256": fingerprint(files[name])}
        for name in PACKAGES
    }
    if args.mode == "refresh":
        for name in PACKAGES:
            update(vendor / name, actual_files[name], files[name])
        write_json(pins_path, pins)
        write_json(hashes_path, expected)
    else:
        recorded = json.loads(hashes_path.read_text(encoding="utf-8"))
        for name in PACKAGES:
            if files[name] != actual_files[name]:
                differing = sorted(
                    path for path in files[name].keys() | actual_files[name].keys()
                    if files[name].get(path) != actual_files[name].get(path)
                )
                raise ValueError(f"{name}: differs from pinned revision in {', '.join(differing)}")
            if recorded.get(name) != expected[name]:
                raise ValueError(f"{name}: snapshot contents or revision differ from vendor/snapshots.json")
        if recorded.keys() != PACKAGES.keys():
            raise ValueError("vendor/snapshots.json has unexpected packages")
    print(f"{args.mode}: {len(PACKAGES)} snapshots at their pinned revisions")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        raise SystemExit(str(error)) from error
