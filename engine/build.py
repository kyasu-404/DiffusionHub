"""Isolated source audit and builds. Never installs, starts or replaces a service."""

import argparse
import hashlib
import json
import os
import subprocess
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
LOCK = json.loads((HERE / "upstream.lock").read_text())


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def require(actual, expected, label):
    if actual != expected:
        raise SystemExit(f"{label}: expected {expected}, got {actual}")


def git(root, *args):
    return subprocess.check_output(["git", "-C", root, *args])


def fetch(root, spec):
    root.mkdir(exist_ok=True)
    git(root, "init", "-q")
    git(root, "fetch", "--quiet", "--no-tags", "--depth=1", spec["url"], spec["commit"])
    if spec.get("originals"):
        git(root, "update-ref", "HEAD", spec["commit"])
        git(root, "checkout", "HEAD", "--", "LICENSE", "patches")
    else:
        git(root, "checkout", "-q", "--detach", "FETCH_HEAD")
    require(git(root, "rev-parse", "HEAD").decode().strip(), spec["commit"], root)
    tree = git(root, "ls-tree", "-rz", "HEAD")
    require(hashlib.sha256(tree).hexdigest(), spec["ls_tree_rz_sha256"], root)
    require(digest(root / "LICENSE"), spec["license_sha256"], root)
    links = {}
    for line in tree.split(b"\0"):
        if line.startswith(b"160000 "):
            meta, name = line.decode().split("\t", 1)
            links[name] = meta.split()[-1]
    modules = spec.get("submodules", {})
    require(links, {k: v["commit"] for k, v in modules.items()}, "gitlinks")
    if "ggml" in modules:
        fetch(root / "ggml", modules["ggml"])
    if "shaderc_sources" in spec:
        manifest = root / "ggml/src/ggml-vulkan/cmake/shaderc/sources.json"
        require(json.loads(manifest.read_text()), spec["shaderc_sources"], manifest)


def patches(folder, checksums):
    result = []
    for name, sha in checksums.items():
        path = folder / name
        require(digest(path), sha, path)
        result.append(path)
    return result


def audit(out, reviewed, reviewed_current):
    ref = out / "reference"
    fetch(ref, LOCK["reference"])
    originals = patches(ref / "patches", LOCK["reference"]["originals"])
    for base in ("historical", "current"):
        src = out / base
        fetch(src, LOCK[base])
        for path in originals + reviewed:
            root = src if path.name == "sd-cpp.patch" else src / "ggml"
            check = subprocess.run(
                ["git", "-C", root, "apply", "--check", path],
                check=False,
                capture_output=True,
                text=True,
                env={**os.environ, "LC_ALL": "C"},
            )
            print(base, path.name, "OK" if not check.returncode else check.stderr)
            expected = base == "historical" or path.name in (
                "conv.patch",
                "im2col.patch",
            )
            require(check.returncode, 0 if expected else 1, path)
            if not expected and "patch does not apply" not in check.stderr:
                raise SystemExit("Unexpected git failure")
        if base == "historical":
            git(src / "ggml", "apply", "--check", *reviewed)
        else:
            sd_patches = [p for p in reviewed_current if p.name.startswith("sd-")]
            ggml_patches = [p for p in reviewed_current if not p.name.startswith("sd-")]
            for path in ggml_patches:
                git(src / "ggml", "apply", "--check", path)
                print("current/ported(ggml)", path.name, "OK")
            git(src / "ggml", "apply", "--check", *ggml_patches)
            for path in sd_patches:
                git(src, "apply", "--check", path)
                print("current/ported(sd)", path.name, "OK")
            if sd_patches:
                git(src, "apply", "--check", *sd_patches)


def write_manifests(out: Path, build: Path, targets: list[str]) -> tuple[str, str]:
    """Write consistent SHA256SUMS for both build root ($out) and archive/package root ($build)."""
    out_sums = "".join(
        f"{digest(build / 'bin' / name)}  build/bin/{name}\n" for name in targets
    )
    pkg_sums = "".join(
        f"{digest(build / 'bin' / name)}  bin/{name}\n" for name in targets
    )
    (out / "SHA256SUMS").write_text(out_sums, encoding="utf-8")
    (build / "SHA256SUMS").write_text(pkg_sums, encoding="utf-8")
    return out_sums, pkg_sums


def package_archive(build: Path, archive_path: Path, targets: list[str]) -> Path:
    """Create release tar.gz whose embedded SHA256SUMS matches extracted bin/<target> paths."""
    pkg_sums = "".join(
        f"{digest(build / 'bin' / name)}  bin/{name}\n" for name in targets
    )
    sums_file = build / "SHA256SUMS"
    sums_file.write_text(pkg_sums, encoding="utf-8")
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive_path, "w:gz") as tar:
        for name in targets:
            tar.add(build / "bin" / name, arcname=f"bin/{name}")
        tar.add(sums_file, arcname="SHA256SUMS")
    return archive_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "variant", choices=("audit", "current", "historical", "vega", "vega-current")
    )
    parser.add_argument("out", type=Path, help="new directory outside the repository")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="disable optimization")
    parser.add_argument(
        "--jobs", type=int, default=None, help="override parallel build jobs"
    )
    parser.add_argument(
        "--archive",
        type=Path,
        default=None,
        help="optional path to write tar.gz archive with matching bin/* SHA256SUMS",
    )
    args = parser.parse_args()
    out = args.out.resolve()
    if out.is_relative_to(HERE.parent) or out.exists():
        parser.error("Choose a new directory outside the repository")
    out.mkdir(parents=True)
    reviewed = patches(HERE / "patches", LOCK["reviewed"])
    reviewed_current = patches(HERE / "patches-current", LOCK["reviewed_current"])
    if args.variant == "audit":
        audit(out, reviewed, reviewed_current)
        return
    base = "current" if args.variant in ("current", "vega-current") else "historical"
    src, build = out / "src", out / "build"
    fetch(src, LOCK[base])
    if args.variant == "vega":
        git(src / "ggml", "apply", "--check", *reviewed)
        git(src / "ggml", "apply", *reviewed)
    elif args.variant == "vega-current":
        sd_patches = [p for p in reviewed_current if p.name.startswith("sd-")]
        ggml_patches = [p for p in reviewed_current if not p.name.startswith("sd-")]
        if ggml_patches:
            git(src / "ggml", "apply", "--check", *ggml_patches)
            git(src / "ggml", "apply", *ggml_patches)
        if sd_patches:
            git(src, "apply", "--check", *sd_patches)
            git(src, "apply", *sd_patches)
    config = LOCK["build"]
    jobs = args.jobs if args.jobs is not None else config["jobs"]
    flags = config["common"] + config["cpu" if args.cpu else "vulkan"]
    if args.smoke:
        flags += config["smoke"]
    targets = config["targets"][base]
    subprocess.run(
        ["cmake", "-S", src, "-B", build, "-G", config["generator"], *flags], check=True
    )
    subprocess.run(
        ["cmake", "--build", build, "-j", str(jobs), "--target", *targets],
        check=True,
        env={**os.environ, "CMAKE_BUILD_PARALLEL_LEVEL": str(jobs)},
    )
    out_sums, _ = write_manifests(out, build, targets)
    if args.archive is not None:
        package_archive(build, args.archive.resolve(), targets)
    print(out_sums)


if __name__ == "__main__":
    main()
