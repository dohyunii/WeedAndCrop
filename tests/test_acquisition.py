"""Exercise download and extraction paths using local data and HTTP doubles."""

from email.message import Message
import hashlib
from io import BytesIO
import json
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from src.data import acquisition


class Response(BytesIO):
    def __init__(self, status: int, content: bytes, **headers: str):
        super().__init__(content)
        self.status = status
        self.headers = Message()
        for header, value in headers.items():
            self.headers[header.replace("_", "-")] = value


def make_tar(path: Path, members: dict[str, bytes]) -> None:
    with tarfile.open(path, "w") as archive:
        for name, contents in members.items():
            member = tarfile.TarInfo(name)
            member.size = len(contents)
            archive.addfile(member, BytesIO(contents))


class AcquisitionTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.cache = self.root / "archives"
        self.cache.mkdir()
        self.data_root = self.root / "raw"
        self.archive = acquisition.Source("fixture.tar", "https://example.org/fixture.tar")

    def test_offline_plan_uses_local_sizes_and_observations(self) -> None:
        observed = acquisition.Source("other.tar", "https://example.org/other.tar", observed_bytes=200)
        (self.cache / self.archive.name).write_bytes(b"fixture")
        with patch.object(acquisition, "SOURCES", (self.archive, observed)), patch.object(acquisition, "urlopen") as http:
            plan = acquisition.plan_sources(self.cache)
        http.assert_not_called()
        self.assertEqual([(entry.bytes, entry.cached) for entry in plan], [(7, True), (200, False)])
        [(location, required, free)] = acquisition.storage_requirements(plan, self.cache, self.data_root)
        self.assertEqual(location, self.root)
        self.assertGreater(required, 407)
        self.assertGreaterEqual(free, 0)
        self.assertFalse(self.data_root.exists())

    def test_interrupted_download_is_resumed_with_validator(self) -> None:
        replies = [
            Response(200, b"abc", Content_Length="6", ETag='"original"'),
            Response(206, b"def", Content_Length="3", Content_Range="bytes 3-5/6", ETag='"original"'),
        ]
        with patch.object(acquisition, "urlopen", side_effect=replies) as http:
            with self.assertRaisesRegex(acquisition.AcquisitionError, "Incomplete download"):
                acquisition.fetch_source(self.archive, self.cache)
            result = acquisition.fetch_source(self.archive, self.cache, hashlib.sha256(b"abcdef").hexdigest())
        request = http.call_args.args[0]
        self.assertEqual(request.get_header("Range"), "bytes=3-")
        self.assertEqual(request.get_header("If-range"), '"original"')
        self.assertEqual(result.read_bytes(), b"abcdef")
        self.assertFalse((self.cache / "fixture.tar.part").exists())

    def test_inconsistent_range_restarts_instead_of_appending(self) -> None:
        replies = [
            Response(200, b"stale", Content_Length="9", ETag='"old"'),
            Response(206, b"bad!", Content_Length="4", Content_Range="bytes 5-8/9", ETag='"new"'),
            Response(200, b"complete", Content_Length="8", ETag='"new"'),
        ]
        with patch.object(acquisition, "urlopen", side_effect=replies) as http:
            with self.assertRaises(acquisition.AcquisitionError):
                acquisition.fetch_source(self.archive, self.cache)
            result = acquisition.fetch_source(self.archive, self.cache)
        self.assertEqual(http.call_count, 3)
        self.assertIsNone(http.call_args.args[0].get_header("Range"))
        self.assertEqual(result.read_bytes(), b"complete")

    def test_bounded_transfer_requests_exact_segments_and_uses_if_range(self) -> None:
        payload = b"abcdefgh"
        replies = [
            Response(206, b"abc", Content_Length="3", Content_Range="bytes 0-2/8", ETag='"original"'),
            Response(206, b"def", Content_Length="3", Content_Range="bytes 3-5/8", ETag='"original"'),
            Response(206, b"gh", Content_Length="2", Content_Range="bytes 6-7/8", ETag='"original"'),
        ]
        with patch.object(acquisition, "urlopen", side_effect=replies) as http:
            result = acquisition.fetch_source(
                self.archive, self.cache, hashlib.sha256(payload).hexdigest(), len(payload), range_bytes=3,
            )
        requests = [call.args[0] for call in http.call_args_list]
        self.assertEqual([req.get_header("Range") for req in requests], ["bytes=0-2", "bytes=3-5", "bytes=6-7"])
        self.assertEqual([req.get_header("If-range") for req in requests], [None, '"original"', '"original"'])
        self.assertEqual(result.read_bytes(), payload)
        self.assertFalse((self.cache / "fixture.tar.part").exists())
        self.assertFalse((self.cache / "fixture.tar.part.json").exists())

    def test_bounded_transfer_resumes_after_a_short_response(self) -> None:
        modified = "Wed, 01 Jan 2025 00:00:00 GMT"
        replies = [
            Response(206, b"abcd", Content_Length="4", Content_Range="bytes 0-3/10", Last_Modified=modified),
            Response(206, b"ef", Content_Length="4", Content_Range="bytes 4-7/10", Last_Modified=modified),
            Response(206, b"ghij", Content_Length="4", Content_Range="bytes 6-9/10", Last_Modified=modified),
        ]
        with patch.object(acquisition, "urlopen", side_effect=replies) as http:
            with self.assertRaisesRegex(acquisition.AcquisitionError, "Incomplete range"):
                acquisition.fetch_source(self.archive, self.cache, expected_bytes=10, range_bytes=4)
            self.assertEqual((self.cache / "fixture.tar.part").read_bytes(), b"abcdef")
            self.assertFalse((self.cache / self.archive.name).exists())
            result = acquisition.fetch_source(self.archive, self.cache, expected_bytes=10, range_bytes=4)
        requests = [call.args[0] for call in http.call_args_list]
        self.assertEqual([req.get_header("Range") for req in requests], ["bytes=0-3", "bytes=4-7", "bytes=6-9"])
        self.assertEqual([req.get_header("If-range") for req in requests], [None, modified, modified])
        self.assertEqual(result.read_bytes(), b"abcdefghij")

    def test_bounded_transfer_leaves_partial_intact_when_resume_headers_conflict(self) -> None:
        cases = [
            (Response(206, b"def", Content_Length="3", Content_Range="bytes 3-5/6", ETag='"changed"'),
             "validator is missing or changed"),
            (Response(206, b"def", Content_Length="3", Content_Range="bytes 3-5/6"),
             "validator is missing or changed"),
            (Response(206, b"def", Content_Length="3", Content_Range="bytes 3-5/7", ETag='"original"'),
             "Resource length changed"),
            (Response(206, b"def", Content_Length="4", Content_Range="bytes 3-5/6", ETag='"original"'),
             "inconsistent byte range"),
            (Response(206, b"de", Content_Length="2", Content_Range="bytes 3-4/6", ETag='"original"'),
             "Unexpected bounded range length"),
            (Response(200, b"abcdef", Content_Length="6", ETag='"original"'),
             "did not honor a bounded range"),
        ]
        for inconsistent, error in cases:
            with self.subTest(error=error), TemporaryDirectory(dir=self.cache) as temp:
                cache = Path(temp)
                start = Response(206, b"abc", Content_Length="3", Content_Range="bytes 0-2/6", ETag='"original"')
                with patch.object(acquisition, "urlopen", side_effect=[start, inconsistent]) as http:
                    with self.assertRaisesRegex(acquisition.AcquisitionError, error):
                        acquisition.fetch_source(self.archive, cache, expected_bytes=6, range_bytes=3)
                self.assertEqual(http.call_count, 2)
                self.assertEqual((cache / "fixture.tar.part").read_bytes(), b"abc")
                self.assertFalse((cache / self.archive.name).exists())

    def test_sha256_mismatch_does_not_promote_incomplete_source(self) -> None:
        with patch.object(acquisition, "urlopen", return_value=Response(200, b"bad", Content_Length="3")):
            with self.assertRaisesRegex(acquisition.AcquisitionError, "SHA-256 mismatch"):
                acquisition.fetch_source(self.archive, self.cache, "0" * 64)
        self.assertFalse((self.cache / self.archive.name).exists())

    def test_bounded_transfer_rejects_undeclared_surplus_bytes(self) -> None:
        response = Response(206, b"abcunexpected", Content_Range="bytes 0-2/3", ETag='"original"')
        with patch.object(acquisition, "urlopen", return_value=response):
            with self.assertRaisesRegex(acquisition.AcquisitionError, "exceeded the declared range"):
                acquisition.fetch_source(self.archive, self.cache, expected_bytes=3, range_bytes=3)
        self.assertEqual((self.cache / "fixture.tar.part").read_bytes(), b"")

    def test_checks_expected_size_without_http_content_length(self) -> None:
        with patch.object(acquisition, "urlopen", return_value=Response(200, b"partial")):
            with self.assertRaisesRegex(acquisition.AcquisitionError, "byte count"):
                acquisition.fetch_source(self.archive, self.cache, expected_bytes=100)
        self.assertFalse((self.cache / self.archive.name).exists())

    def test_install_release_preserves_annotations_and_records_replacement(self) -> None:
        replacement = acquisition.Source("ave-0357-0008.jpg", "https://example.org/image.jpg", replacement=True)
        make_tar(self.cache / self.archive.name, {
            "images/ave-0357-0008.jpg": b"corrupt original",
            "bboxes/ave-0357-0008.csv": b"0,0,1,1,22,1,1\n",
            "labelIds/CropAndWeed/ave-0357-0008.png": b"mask fixture",
            "params/ave-0357-0008.csv": b"metadata fixture",
        })
        corrected_bytes = b"\xff\xd8\xffcorrected JPEG fixture"
        (self.cache / replacement.name).write_bytes(corrected_bytes)
        self.data_root.mkdir()
        with patch.object(acquisition, "SOURCES", (self.archive, replacement)):
            first = acquisition.install_release(self.cache, self.data_root, {})
            repeated = acquisition.install_release(self.cache, self.data_root, {})
            with self.assertRaisesRegex(acquisition.AcquisitionError, "'full' scope"):
                acquisition.install_release(self.cache, self.data_root, {}, annotations_only=True)
        self.assertEqual(first, repeated)
        self.assertEqual(first["scope"], "full")
        self.assertEqual((self.data_root / "images" / replacement.name).read_bytes(), corrected_bytes)
        self.assertEqual((self.data_root / "bboxes" / "ave-0357-0008.csv").read_bytes(), b"0,0,1,1,22,1,1\n")
        self.assertTrue(first["sources"][1]["replaced_archive_image"])
        manifest_path = self.data_root / acquisition.MANIFEST_NAME
        self.assertEqual(json.loads(manifest_path.read_text(encoding="utf-8")), first)
        with patch.object(acquisition, "SOURCES", (self.archive, replacement)):
            self.assertEqual(acquisition.load_checksums(manifest_path), {
                entry["name"]: entry["sha256"] for entry in first["sources"]
            })

    def test_annotations_only_cli_uses_selected_cache_and_refuses_full_claim(self) -> None:
        from contextlib import redirect_stdout
        from io import StringIO

        from scripts.download_dataset import main

        image_archive = acquisition.Source("images.tar", "https://example.org/images.tar")
        make_tar(self.cache / self.archive.name, {
            "bboxes/ave-0357-0008.csv": b"0,0,1,1,22,1,1\n",
            "labelIds/CropAndWeed/ave-0357-0008.png": b"mask fixture",
            "params/ave-0357-0008.csv": b"metadata fixture",
        })
        args = ["--annotations-only", "--extract-only", "--data-root", str(self.data_root), "--archive-dir", str(self.cache)]
        with patch.object(acquisition, "SOURCES", (self.archive, image_archive)), patch.object(acquisition, "urlopen") as http:
            with redirect_stdout(StringIO()):
                self.assertEqual(main(args), 0)
                self.assertEqual(main(args), 0)
            with self.assertRaisesRegex(acquisition.AcquisitionError, "'annotations-only' scope"):
                acquisition.install_release(self.cache, self.data_root, {})
        http.assert_not_called()
        manifest = json.loads((self.data_root / acquisition.MANIFEST_NAME).read_text(encoding="utf-8"))
        self.assertEqual(manifest["scope"], "annotations-only")
        self.assertEqual([entry["name"] for entry in manifest["sources"]], [self.archive.name])
        self.assertFalse((self.data_root / "images").exists())

    def test_extraction_accepts_identical_release_documents_and_rejects_conflicts(self) -> None:
        first, second = self.cache / "first.tar", self.cache / "second.tar"
        documents = {"README.txt": b"release", "LICENCE.txt": b"terms"}
        make_tar(first, documents)
        make_tar(second, documents)
        self.data_root.mkdir()
        paths = {}
        acquisition._extract_tar(first, self.data_root, paths)
        acquisition._extract_tar(second, self.data_root, paths)
        self.assertEqual((self.data_root / "LICENCE.txt").read_bytes(), b"terms")
        make_tar(second, {"LICENCE.txt": b"changed"})
        with self.assertRaisesRegex(acquisition.AcquisitionError, "Conflicting release document"):
            acquisition._extract_tar(second, self.data_root, paths)
        self.assertEqual((self.data_root / "LICENCE.txt").read_bytes(), b"terms")

    def test_rejects_path_traversal_and_windows_aliases(self) -> None:
        for unsafe in ("../escape", "images/../../escape", "C:/escape", "images\\escape", "images/NUL.jpg"):
            with self.subTest(unsafe=unsafe), patch.object(acquisition, "SOURCES", (self.archive,)):
                make_tar(self.cache / self.archive.name, {"images/valid.jpg": b"ok", unsafe: b"unsafe"})
                with self.assertRaisesRegex(acquisition.AcquisitionError, "Unsafe TAR path"):
                    acquisition.install_release(self.cache, self.data_root, {})
                self.assertFalse(self.data_root.exists())
                self.assertFalse((self.root / "escape").exists())

    def test_rejects_links(self) -> None:
        with tarfile.open(self.cache / self.archive.name, "w") as tar:
            member = tarfile.TarInfo("images/link.jpg")
            member.type = tarfile.SYMTYPE
            member.linkname = "../../outside"
            tar.addfile(member)
        with patch.object(acquisition, "SOURCES", (self.archive,)):
            with self.assertRaisesRegex(acquisition.AcquisitionError, "Unsupported TAR member type"):
                acquisition.install_release(self.cache, self.data_root, {})
        self.assertFalse(self.data_root.exists())

    def test_rejects_tar_with_missing_end_records(self) -> None:
        path = self.cache / self.archive.name
        make_tar(path, {"images/valid.jpg": b"ok"})
        path.write_bytes(path.read_bytes()[:1024])
        with patch.object(acquisition, "SOURCES", (self.archive,)):
            with self.assertRaisesRegex(acquisition.AcquisitionError, "TAR end records"):
                acquisition.install_release(self.cache, self.data_root, {})
        self.assertFalse(self.data_root.exists())

    def test_protects_existing_unmanaged_raw_root(self) -> None:
        self.data_root.mkdir()
        sentinel = self.data_root / "original.txt"
        sentinel.write_text("keep", encoding="utf-8")
        with self.assertRaisesRegex(acquisition.AcquisitionError, "Dataset root is populated"):
            acquisition.install_release(self.cache, self.data_root, {})
        self.assertEqual(sentinel.read_text(encoding="utf-8"), "keep")

    def test_cache_lock_is_exclusive_and_released(self) -> None:
        with acquisition.cache_lock(self.cache):
            with self.assertRaisesRegex(acquisition.AcquisitionError, "cache is in use"):
                with acquisition.cache_lock(self.cache):
                    self.fail("A second acquisition acquired the same lock")
        with acquisition.cache_lock(self.cache):
            self.assertTrue((self.cache / ".acquisition.lock").exists())
