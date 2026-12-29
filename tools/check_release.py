"""Exercise release guards without publishing or invoking external workflows."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import release
from _support import checked_module, source_hash, source_manifest


class ReleaseContracts(unittest.TestCase):
    def test_explicit_tag_publication(self):
        release.validate_request("v0.2.0", "refs/heads/development", "false")
        release.validate_request("v0.2.0", "refs/tags/v0.2.0", "true")
        with self.assertRaisesRegex(ValueError, "matching version-tag"):
            release.validate_request("v0.2.0", "refs/heads/development", "true")
        with self.assertRaises(ValueError):
            release.validate_request("v0.2.0", "", "")

    def test_community_rejects_dirty_or_different_commit(self):
        with patch.object(release, "run", return_value=" M README.md"):
            with self.assertRaisesRegex(ValueError, "clean committed"):
                release.community(Path("unused"))
        with (
            patch.object(release, "run", return_value=""),
            patch.object(release, "head", return_value="a" * 40),
        ):
            with self.assertRaisesRegex(ValueError, "checked-out recipe"):
                release.community(Path("unused"), commit="b" * 40)

    def test_publish_requires_matching_fresh_install(self):
        recipe = release.spec()
        name = recipe["package"]["name"]
        version = recipe["package"]["version"]
        filename = f"{name}-{version}-{recipe['build']['string']}.conda"
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "osx-arm64").mkdir()
            artifact = root / "osx-arm64" / filename
            artifact.write_bytes(b"fixture")
            digest = hashlib.sha256(artifact.read_bytes()).hexdigest()
            report = {
                "name": name,
                "version": version,
                "subdir": "osx-arm64",
                "source_commit": "a" * 40,
                "recipe_sha256": hashlib.sha256(
                    release.RECIPE.read_bytes()
                ).hexdigest(),
                "artifact": filename,
                "sha256": digest,
                "installed_tests": "passed",
                "privacy_scan": "passed",
                "licenses": "unchanged",
            }
            (root / "release.json").write_text(json.dumps(report))
            with (
                patch.object(release, "OUTPUT", root),
                patch.object(release, "head", return_value="a" * 40),
                patch.object(release, "native_subdir", return_value="osx-arm64"),
            ):
                self.assertEqual(release.checked_artifact()[0], artifact)
                with self.assertRaises(FileNotFoundError):
                    release.checked_artifact(require_installed=True)
                receipt = {
                    "status": "passed",
                    "fresh_environment": True,
                    **{
                        k: report[k]
                        for k in ("sha256", "source_commit", "recipe_sha256")
                    },
                }
                (root / "installed.json").write_text(json.dumps(receipt))
                self.assertEqual(
                    release.checked_artifact(require_installed=True)[0], artifact
                )
                receipt["sha256"] = "0" * 64
                (root / "installed.json").write_text(json.dumps(receipt))
                with self.assertRaisesRegex(ValueError, "stale fresh"):
                    release.checked_artifact(require_installed=True)

    def test_gpu_evidence_requires_both_exact_hardware_runs(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            manifest = [{"path": "fixture", "sha256": "a" * 64}]
            with (
                patch.object(release, "verification_manifest", return_value=manifest),
                patch.object(release, "source_hash", return_value="b" * 64),
                patch.object(release, "source_manifest", return_value=manifest),
            ):
                for backend in ("metal", "cuda"):
                    report = {
                        "status": "passed",
                        "hardware_execution": True,
                        "verified_inputs": manifest,
                        "source_sha256": "b" * 64,
                        "mojo": "Mojo 1.3.0 (2016d0cd)",
                        "device": "DEVICE: test API: " + backend,
                        "compiled_module_sha256": "c" * 64,
                        "module_build": {
                            "compiler": "Mojo 1.3.0 (2016d0cd)",
                            "source_sha256": "b" * 64,
                            "files": manifest,
                            "package_sha256": "c" * 64,
                        },
                        **{
                            name: "native GPU contracts passed"
                            for name in (
                                "indexed_rows",
                                "gpu_mask",
                                "max_matmul",
                                "max_dispatch",
                                "gpu_replay",
                                "gpu_dynamic",
                                "gpu_static_index",
                            )
                        },
                        "float64_cuda": "hardware precision contracts passed",
                    }
                    (root / f"axisweave-gpu-{backend}.json").write_text(
                        json.dumps(report)
                    )
                release.require_gpu_evidence(root)
                path = root / "axisweave-gpu-cuda.json"
                report = json.loads(path.read_text())
                for key, wrong in (
                    ("source_sha256", "d" * 64),
                    ("package_sha256", "d" * 64),
                    ("compiler", "old"),
                    ("files", []),
                ):
                    with self.subTest(key=key):
                        changed = {
                            **report,
                            "module_build": {**report["module_build"], key: wrong},
                        }
                        path.write_text(json.dumps(changed))
                        with self.assertRaisesRegex(ValueError, "stale native GPU"):
                            release.require_gpu_evidence(root)
                report["hardware_execution"] = False
                path.write_text(json.dumps(report))
                with self.assertRaisesRegex(ValueError, "stale native GPU"):
                    release.require_gpu_evidence(root)

    def test_compiled_module_requires_matching_manifest_and_bytes(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            module = root / "axisweave.mojoc"
            module.write_bytes(b"fixture")
            compiler = "Mojo 1.3.0 (test)"
            record = {
                "source_sha256": source_hash("axisweave"),
                "files": source_manifest("axisweave"),
                "package_sha256": hashlib.sha256(module.read_bytes()).hexdigest(),
            }
            manifest = root / "manifest.json"
            with self.assertRaises(FileNotFoundError):
                checked_module(root, compiler)
            manifest.write_text(
                json.dumps({"mojo": compiler, "packages": {"axisweave": record}})
            )
            self.assertEqual(
                checked_module(root, compiler), {**record, "compiler": compiler}
            )
            with self.assertRaisesRegex(ValueError, "does not match"):
                checked_module(root, "old")
            module.write_bytes(b"different module")
            with self.assertRaisesRegex(ValueError, "does not match"):
                checked_module(root, compiler)


if __name__ == "__main__":
    unittest.main()
