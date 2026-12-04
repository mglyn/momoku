# SPDX-License-Identifier: GPL-3.0-only
"""Real CMake regressions; run explicitly with CMake, Ninja and a C++ compiler."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--cmake", default="cmake")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    source = args.source.resolve()
    env = dict(os.environ)
    env.pop("MOMOKU_NNUE_WEIGHT", None)

    def run(*command, success=True):
        result = subprocess.run(command, cwd=source, env=env, text=True,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        if (result.returncode == 0) != success:
            raise AssertionError(f"{command}\n{result.stdout}")
        return result.stdout

    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    with tempfile.TemporaryDirectory(prefix="momoku-build-contract-") as tmp:
        root = Path(tmp)
        a, b = root / "portable", root / "native"

        def configure(preset, build, *options, success=True):
            return run(args.cmake, "--preset", preset, "-B", str(build),
                       "-DMOMOKU_NNUE_TEST_WEIGHT=", *options, success=success)

        def build(tree):
            run(args.cmake, "--build", str(tree), "--target", "momoku", "-j", str(args.jobs))
            return Path((tree / "engine-path-Release.txt").read_text().strip()).resolve()

        configure("linux-release", a, "-DBUILD_TESTING=OFF", "-DMOMOKU_ENABLE_NATIVE=OFF")
        first = build(a)
        original_hash = digest(first)
        configure("linux-nnue-sse", b, "-DBUILD_TESTING=OFF", "-DMOMOKU_ENABLE_NATIVE=ON")
        second = build(b)
        assert first != second, "different build trees share an executable"
        assert first.is_relative_to(a) and second.is_relative_to(b), "output escaped its build tree"
        assert original_hash != digest(second), "test requires distinct portable/native binaries"
        assert digest(first) == original_hash, "building B overwrote A"
        assert build(a) == first and digest(first) == original_hash, "A/B/A changed A's binary"
        print("PASS: portable A / native B / incremental A retain independent binaries", flush=True)

        fixture_build = root / "fixtures"
        configure("linux-release", fixture_build)

        def registered():
            ctest = str(Path(args.cmake).with_name("ctest")) if Path(args.cmake).is_absolute() else "ctest"
            data = json.loads(run(ctest, "--test-dir", str(fixture_build), "--show-only=json-v1"))
            return {test["name"]: test for test in data["tests"]}

        assert "momoku.nnue.search" not in registered(), "empty fixture should allow weightless builds"
        for invalid in (root / "missing-weight.bin", root):
            output = configure("linux-release", fixture_build,
                               f"-DMOMOKU_NNUE_TEST_WEIGHT={invalid.as_posix()}", success=False)
            assert "must name an existing file" in output and invalid.as_posix() in output
        fixture = root / "fixture.bin"
        fixture.write_bytes(b"registration-only fixture; never loaded by this test")
        configure("linux-release", fixture_build, f"-DMOMOKU_NNUE_TEST_WEIGHT={fixture.as_posix()}")
        # Build the test driver so CTest exposes its full command in JSON.
        run(args.cmake, "--build", str(fixture_build), "--target", "momoku_search_tests",
            "-j", str(args.jobs))
        tests = registered()
        for name in ("momoku.nnue.search", "momoku.protocol.replies"):
            assert fixture.as_posix() in tests[name]["command"], f"{name} lost its explicit fixture"
        print("PASS: empty, missing, directory and existing weight paths handled explicitly", flush=True)


if __name__ == "__main__":
    main()
