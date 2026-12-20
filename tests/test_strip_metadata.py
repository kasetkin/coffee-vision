"""coffeecv.strip_metadata (ticket ML-3, D13): private tags go, pixels and every other tag stay, and a photo
that fails any check keeps its original bytes. Plain unittest, on JPEG and HEIC fixtures written to a
temp dir (Orientation 6, an sRGB ICC profile, GPS, an artist and a serial number), plus one real Pixel DNG
and one real iPhone 16 HEIC when the DVC data is present.

    python -m unittest discover -s tests -p 'test_strip_metadata.py'

Needs exiftool (libimage-exiftool-perl, in the devcontainer).
"""
from __future__ import annotations

import csv
import io
import json
import os
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pillow_heif
from PIL import Image, ImageCms

from coffeecv import strip_metadata as sm
from coffeecv.config import REPO_ROOT

from tests._tiers import real_data

HAVE_EXIFTOOL = shutil.which("exiftool") is not None
# OPS-37 D10: a kept Pixel 9 Pro DNG; the 2026-07-24 one left the stores with dataset/2026-07-24__first_pictures.
DNG = REPO_ROOT / "dataset/segmenter_positives/20261027_135600_Pixel_9_Pro_Guatemala.dng"
# ML-6 D10: two of its auxiliary images are 10-bit, which pillow-heif cannot decode.
IPHONE16 = REPO_ROOT / "dataset/segmenter_positives/IMG_7252.HEIC"
# ML-28: the dataset's first CR3s, a Canon EOS 90D's.
CR3 = REPO_ROOT / "dataset/random_date_raccoon/class_014__Colombia_Excelso/20261109_170905_Canon_EOS_90D_Colombia.CR3"
# 16320x12240, above Pillow's own limit (tests/test_large_photos.py).
GALAXY_200MP = REPO_ROOT / "dataset/segmenter_positives/20261028_112339_Galaxy_Z_Fold8_Ultra_Brazil.jpg"
PRIVATE = ["-GPSLatitude=48.1", "-GPSLatitudeRef=N", "-GPSLongitude=11.5", "-GPSLongitudeRef=E",
           "-Artist=Someone", "-SerialNumber=SN123", "-ExifIFD:DateTimeOriginal=2026:10:05 10:00:00"]


def write_fixture(path: Path) -> Path:
    """A small photo with kept fields (Orientation, ICC, Make, Model, DateTimeOriginal) and private ones."""
    pillow_heif.register_heif_opener()
    im = Image.fromarray(np.random.default_rng(0).integers(0, 255, (64, 96, 3), dtype=np.uint8))
    exif = Image.Exif()
    exif[0x0112], exif[0x010F], exif[0x0110] = 6, "TestMake", "TestModel"
    icc = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    im.save(path, exif=exif.tobytes(), icc_profile=icc, quality=90)
    subprocess.run(["exiftool", "-q", "-overwrite_original", *PRIVATE, str(path)], check=True)
    return path


def write_gif(path: Path) -> Path:
    """A small GIF as GIMP exports one (a palette, its comment) with private XMP."""
    im = Image.fromarray(np.random.default_rng(0).integers(0, 255, (64, 96, 3), dtype=np.uint8)).quantize(255)
    im.save(path, comment=b"Created with GIMP")
    subprocess.run(["exiftool", "-q", "-overwrite_original", "-XMP:GPSLatitude=48.1", "-XMP:GPSLongitude=11.5",
                    "-XMP-dc:Creator=Someone", str(path)], check=True)
    return path


def write_jxl(path: Path, private: bool = True, bits: int = 8) -> Path:
    """A small lossless JPEG XL, a bare codestream as the owner's raw developer writes one; with `private`, wrapped
    in a container with an Exif box (kept Make and Orientation, GPS, a serial) and an XMP box (GPS, a creator)."""
    import imagecodecs
    dtype = np.uint8 if bits == 8 else np.uint16
    rgb = np.random.default_rng(0).integers(0, 2**bits, (64, 96, 3)).astype(dtype)
    path.write_bytes(imagecodecs.jpegxl_encode(rgb, lossless=True, bitspersample=bits))
    if private:   # -m: exiftool wraps a bare codestream in a container to write it
        subprocess.run(["exiftool", "-m", "-q", "-overwrite_original", "-Make=TestMake", "-Orientation#=6",
                        "-ExifIFD:DateTimeOriginal=2026:11:13 17:27:01", "-GPSLatitude=48.1", "-GPSLatitudeRef=N",
                        "-SerialNumber=SN123", "-XMP:GPSLongitude=11.5",
                        "-XMP-dc:Creator=Someone", str(path)], check=True)
    return path


def manifest_rows(path: Path) -> list[dict]:
    return list(csv.DictReader(line for line in path.read_text().splitlines() if not line.startswith("#")))


def run_main(*argv: str) -> tuple[int, str]:
    """sm.main's exit code and what it printed on stdout."""
    with redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()):
        code = sm.main(list(argv))
    return code, out.getvalue()


def samsung_trailer(blocks: dict[int, tuple[bytes, bytes]]) -> bytes:
    """A Samsung SEF trailer as a Galaxy appends it after a JPEG: {type: (name, value)} blocks, the SEFH
    directory pointing back at them, its length and SEFT (the layout of the 2026-10-23 photos, made-up values)."""
    body, entries = b"", []
    for typ, (name, value) in blocks.items():
        block = struct.pack("<HHI", 0, typ, len(name)) + name + value
        entries.append((typ, len(body), len(block)))
        body += block
    directory = b"SEFH" + struct.pack("<II", 107, len(entries)) + b"".join(
        struct.pack("<HHII", 0, typ, len(body) - start, size) for typ, start, size in entries)
    return body + directory + struct.pack("<I", len(directory)) + b"SEFT"


SAMSUNG = {0x0A01: (b"Image_UTC_Data", b"1700000000000"), 0x0AA1: (b"MCC_Data", b"262")}


def jpeg_segment(marker: int, payload: bytes) -> bytes:
    """A JPEG APPn segment: its marker, its length (counting itself) and `payload`."""
    return bytes([0xFF, marker]) + struct.pack(">H", len(payload) + 2) + payload


def insert_after_soi(path: Path, *segments: bytes) -> Path:
    data = path.read_bytes()
    path.write_bytes(data[:2] + b"".join(segments) + data[2:])
    return path


def gopro_app6(serial: bytes = b"C3281324758958") -> bytes:
    """A GoPro's APP6 segment as a HERO7 or HERO9 writes one (ML-44 R7), with only its camera serial number: GPMF's
    CASN key, type c, a string padded to 4 bytes (made-up value)."""
    klv = b"CASN" + b"c" + bytes([1]) + struct.pack(">H", len(serial)) + serial + b"\0" * (-len(serial) % 4)
    return jpeg_segment(0xE6, b"GoPro\0" + klv)


def xmp_app1(serial: str = "053072036859") -> bytes:
    """An XMP APP1 segment with a serial number and a lens, as a Canon EOS 100D's edited JPEG repeats it (ML-44 R7)."""
    packet = ('<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
              '<rdf:Description xmlns:aux="http://ns.adobe.com/exif/1.0/aux/" aux:SerialNumber="%s" '
              'aux:Lens="EF-S10-18mm"/></rdf:RDF></x:xmpmeta>' % serial)
    return jpeg_segment(0xE1, b"http://ns.adobe.com/xap/1.0/\0" + packet.encode())


def set_mpf_image_type(path: Path, entry: int, attribute: int) -> None:
    """Set MP entry `entry`'s (0-based) attribute in a JPEG's MPF index: 0x010001 is a Large Thumbnail (VGA
    equivalent), which exiftool lists as PreviewImage."""
    b = bytearray(path.read_bytes())
    tiff = b.index(b"MPF\0") + 4
    bo = "<" if b[tiff:tiff + 2] == b"II" else ">"
    ifd = tiff + struct.unpack_from(bo + "I", b, tiff + 4)[0]
    for k in range(struct.unpack_from(bo + "H", b, ifd)[0]):
        tag, _, _, value = struct.unpack_from(bo + "HHII", b, ifd + 2 + 12 * k)
        if tag == 0xB002:                                      # MPEntry: 16 bytes per image
            struct.pack_into(bo + "I", b, tiff + value + 16 * entry, attribute)
            path.write_bytes(bytes(b))
            return
    raise ValueError("no MPEntry")


def flip_coded_byte(path: Path, item_id: int) -> None:
    """Change one bit in the middle of a HEIF item's coded data, stored in the file (iloc method 0)."""
    method, _, [(off, length), *_] = sm._heif_meta(path.read_bytes())["extents"][item_id]
    assert method == 0, method
    b = bytearray(path.read_bytes())
    b[off + length // 2] ^= 1
    path.write_bytes(bytes(b))


class TestImports(unittest.TestCase):
    """ML-14 D8: a worker spawned for the strip imports the module afresh; it must not pay for torch, and it
    must get the dataset's pixel limit, not Pillow's."""

    def test_no_torch_and_the_dataset_pixel_limit(self):
        code = ("import json, sys\nfrom PIL import Image\nimport coffeecv.strip_metadata\n"
                "from coffeecv.photo_io import DATASET_MAX_PIXELS\n"
                "print(json.dumps(['torch' in sys.modules, Image.MAX_IMAGE_PIXELS, DATASET_MAX_PIXELS]))")
        out = subprocess.run([sys.executable, "-c", code], cwd=REPO_ROOT, capture_output=True, text=True, timeout=300)
        self.assertEqual(out.returncode, 0, out.stderr[-2000:])
        self.assertEqual(json.loads(out.stdout.splitlines()[-1]), [False, 2**28, 2**28])

    @real_data
    @unittest.skipUnless(GALAXY_200MP.exists(), "the 2026-10-28 200 MP photo is not present (dvc pull)")
    def test_a_200_mp_photo_digests(self):
        self.assertRegex(sm.pixel_digest(GALAXY_200MP), r"^[0-9a-f]{64}$")


class TestIsDenied(unittest.TestCase):
    """ML-41 D5: exiftool files C2PA's salt tags under family-0 JUMBF but family-1 Jpeg2000; the box is denied
    whatever the family-1 group, while a genuine Jpeg2000 tag stays compared."""

    def test_the_c2pa_salt_tags_are_denied(self):
        for key in ("JUMBF:Jpeg2000:C2PAHashDataSalt", "JUMBF:Jpeg2000:C2PAActionsV2Salt"):
            self.assertTrue(sm.is_denied(key), key)

    def test_a_family_0_jpeg2000_tag_is_not_denied(self):
        self.assertFalse(sm.is_denied("Jpeg2000:Jpeg2000:ImageHeaderBox"))
        self.assertTrue(sm.is_compared("Jpeg2000:Jpeg2000:ImageHeaderBox"))

    def test_a_gopros_app6_and_googles_older_xmp_blobs_are_denied(self):
        """ML-44 R7: a GoPro's APP6 holds its serial number and a media id beside its settings, a maker note in all
        but name; an older Pixel writes the HDR+ maker note and a shot log under names of their own."""
        for key in ("APP6:GoPro:CameraSerialNumber", "APP6:GoPro:MediaUniqueID", "APP6:GoPro:Model",
                    "XMP:XMP-GCamera:HDRPMakerNote", "XMP:XMP-GCamera:ShotLogData"):
            self.assertTrue(sm.is_denied(key), key)
        self.assertTrue(sm.is_compared("XMP:XMP-GCamera:GFileMetadata"))


class TestAuditOnAC2paPixelJpeg(unittest.TestCase):
    """ML-41 D5 at the audit the dry run fails a photo by (`compare`), fed the tag KEYS exiftool listed on a real C2PA
    Pixel JPEG (class 005, 2026-12-04) before and after the strip. The fixture holds names only, no values."""

    FIXTURE = Path(__file__).parent / "fixtures" / "c2pa_pixel_jpeg_tag_keys.json"

    def listings(self):
        keys = json.loads(self.FIXTURE.read_text())
        # compare() needs values: the same placeholder for a key before and after, so only presence is audited.
        return ({k: "v" for k in keys["before"]}, {k: "v" for k in keys["after"]})

    def test_the_salt_tags_are_in_the_listing_and_go_without_a_problem(self):
        before, after = self.listings()
        salts = {"JUMBF:Jpeg2000:C2PAHashDataSalt", "JUMBF:Jpeg2000:C2PAActionsV2Salt"}
        self.assertLessEqual(salts, set(before))
        self.assertFalse(salts & set(after))
        removed, problems = sm.compare(before, after, ".jpg")
        self.assertEqual(problems, [])
        self.assertLessEqual(salts, set(removed))


@unittest.skipUnless(HAVE_EXIFTOOL, "exiftool is not installed (libimage-exiftool-perl)")
class TestStrip(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)

    def assert_clean_and_lossless(self, path: Path):
        before = sm.read_tags(path)
        pixels = sm.pixel_digest(path)
        manifest = self.tmp / "manifest.csv"
        self.assertEqual(sm.main([str(path), "--manifest", str(manifest)]), 0)
        after = sm.read_tags(path)
        self.assertEqual([k for k in after if sm.is_denied(k)], [])
        self.assertEqual(sm.pixel_digest(path), pixels)
        for tag in ("Orientation", "ICC_Profile", "Make", "Model", "DateTimeOriginal"):
            keys = [k for k in before if k.endswith(f":{tag}") and sm.is_compared(k)]
            self.assertTrue(keys, tag)
            for k in keys:
                self.assertEqual(after.get(k), before[k], k)
        [row] = list(csv.DictReader(line for line in manifest.read_text().splitlines() if not line.startswith("#")))
        self.assertEqual(row["sha256_after"], sm.sha256_file(path))
        self.assertNotEqual(row["sha256_before"], row["sha256_after"])
        self.assertIn("EXIF:GPS:GPSLatitude", row["removed"].split())
        self.assertIn("EXIF:IFD0:Artist", row["removed"].split())
        # A second run finds the photo in the manifest with the recorded bytes and leaves it alone.
        self.assertEqual(sm.main([str(path), "--manifest", str(manifest)]), 0)
        self.assertEqual(len(manifest.read_text().splitlines()), 5)   # 3 header lines, the columns, one row

    def test_jpeg(self):
        self.assert_clean_and_lossless(write_fixture(self.tmp / "a.jpg"))

    def test_heic(self):
        self.assert_clean_and_lossless(write_fixture(self.tmp / "a.heic"))

    def test_samsung_trailer_is_cut(self):
        """2026-10-23: a Galaxy JPEG ends with an SEF trailer exiftool reads but cannot delete; it is cut, and
        the photo before it is what exiftool wrote."""
        path = write_fixture(self.tmp / "a.jpg")
        path.write_bytes(path.read_bytes() + samsung_trailer(SAMSUNG))
        self.assertIn("MakerNotes:Samsung:MCCData", sm.read_tags(path))
        self.assert_clean_and_lossless(path)
        self.assertEqual(sm.samsung_trailer_start(path.read_bytes()), None)
        self.assertTrue(path.read_bytes().endswith(b"\xff\xd9"))

    def test_trailer_start_is_its_earliest_block(self):
        trailer = samsung_trailer(SAMSUNG)
        self.assertEqual(sm.samsung_trailer_start(b"jpeg" + trailer), 4)
        self.assertEqual(sm.samsung_trailer_start(b"jpeg\xff\xd9"), None)

    def test_malformed_samsung_trailer_fails(self):
        path = write_fixture(self.tmp / "a.jpg")
        trailer = bytearray(samsung_trailer(SAMSUNG))
        trailer[-8] += 1                                # the directory's length no longer matches
        path.write_bytes(path.read_bytes() + bytes(trailer))
        sha = sm.sha256_file(path)
        row = sm.strip_one(path, dry_run=False)
        self.assertTrue(any("Samsung trailer" in p for p in row["problems"]), row["problems"])
        self.assertEqual(sm.sha256_file(path), sha)

    def test_samsung_trailer_is_cut_from_a_jpeg_xl_dng(self):
        """ML-31: the Fold8 Ultra's DNGs (JPEG XL LinearRaw) end with the same SEF trailer, after the main image's
        data; it is cut, and the photo before it reads as before (coffeecv.linear_dng)."""
        from coffeecv import linear_dng
        from tests.test_linear_dng import dng, ramp
        path = self.tmp / "a.dng"
        path.write_bytes(dng(ramp()) + samsung_trailer(SAMSUNG))
        self.assertIn("MakerNotes:Samsung:MCCData", sm.read_tags(path))
        digest = sm.pixel_digest(path)
        row = sm.strip_one(path, dry_run=False)
        self.assertEqual(row["problems"], [])
        data = path.read_bytes()
        self.assertIsNone(sm.samsung_trailer_start(data))
        self.assertNotIn("MakerNotes:Samsung:MCCData", sm.read_tags(path))
        self.assertEqual(sm.pixel_digest(path), digest)
        info = linear_dng.parse(data)
        self.assertEqual(linear_dng.data_end(data), max(o + n for o, n, _, _ in info.pieces))

    def test_a_trailer_cut_into_a_dngs_data_fails(self):
        from tests.test_linear_dng import dng, ramp
        path = self.tmp / "a.dng"
        path.write_bytes(dng(ramp()) + samsung_trailer(SAMSUNG))
        sha = sm.sha256_file(path)
        with mock.patch.object(sm, "samsung_trailer_start", return_value=100):
            row = sm.strip_one(path, dry_run=False)
        self.assertTrue(any("inside the file's image data" in p for p in row["problems"]), row["problems"])
        self.assertEqual(sm.sha256_file(path), sha)

    def check_fails_untouched(self, path: Path, expect: str, **patches):
        sha = sm.sha256_file(path)
        with mock.patch.multiple(sm, **patches):
            row = sm.strip_one(path, dry_run=False)
        self.assertTrue(any(expect in p for p in row["problems"]), row["problems"])
        self.assertEqual(sm.sha256_file(path), sha)
        self.assertEqual([p.name for p in self.tmp.iterdir() if p.name.startswith(".")], [])  # no temp left

    def test_pixel_difference_leaves_the_original(self):
        path = write_fixture(self.tmp / "a.jpg")
        real = sm.pixel_digest
        self.check_fails_untouched(path, "decoded pixels differ",
                                   pixel_digest=lambda p: real(p) if p == path else "different")

    def test_surviving_deny_listed_tag_fails(self):
        path = write_fixture(self.tmp / "a.jpg")
        self.check_fails_untouched(path, "deny-listed tag survived: EXIF:GPS",
                                   DELETE_ARGS=[a for a in sm.DELETE_ARGS if not a.startswith("-gps")])

    def test_dropped_orientation_fails(self):
        path = write_fixture(self.tmp / "a.jpg")
        self.check_fails_untouched(path, "kept field lost: EXIF:IFD0:Orientation",
                                   DELETE_ARGS=sm.DELETE_ARGS + ["-ifd0:orientation="])

    def test_dropped_icc_profile_fails(self):
        path = write_fixture(self.tmp / "a.jpg")
        self.check_fails_untouched(path, "kept field lost: ICC_Profile:ICC_Profile",
                                   DELETE_ARGS=sm.DELETE_ARGS + ["-icc_profile:all="])

    def test_gif(self):
        """2026-11-11, the owner kept a GIF in the dataset: a GIF has no EXIF; its private metadata is XMP, which goes,
        and its comment stays. The photo is found in a folder like any other."""
        path = write_gif(self.tmp / "a.gif")
        pixels = sm.pixel_digest(path)
        manifest = self.tmp / "manifest.csv"
        self.assertEqual(sm.main([str(self.tmp), "--manifest", str(manifest)]), 0)
        after = sm.read_tags(path)
        self.assertEqual([k for k in after if sm.is_denied(k)], [])
        self.assertEqual(sm.pixel_digest(path), pixels)
        self.assertIn("Created with GIMP", after.values())
        [row] = manifest_rows(manifest)
        self.assertEqual(row["path"].rsplit("/", 1)[-1], "a.gif")
        self.assertIn("XMP:XMP-exif:GPSLatitude", row["removed"].split())
        self.assertIn("XMP:XMP-dc:Creator", row["removed"].split())

    def test_every_frame_of_a_gif_counts(self):
        """A GIF may hold several frames; a change in any of them is a pixel difference."""
        rng = np.random.default_rng(0)
        frames = [Image.fromarray(rng.integers(0, 255, (16, 16, 3), dtype=np.uint8)).quantize(64) for _ in range(2)]
        frames[0].save(self.tmp / "a.gif", save_all=True, append_images=frames[1:])
        frames[1].putpixel((3, 3), (frames[1].getpixel((3, 3)) + 1) % 64)
        frames[0].save(self.tmp / "b.gif", save_all=True, append_images=frames[1:])
        self.assertNotEqual(sm.pixel_digest(self.tmp / "a.gif"), sm.pixel_digest(self.tmp / "b.gif"))

    def test_jxl(self):
        """2026-11-13, ML-28 D4: intake takes JPEG XL. A JPEG XL's metadata is its Exif and XMP boxes: the private tags
        go, Make and Orientation stay, the pixels are unchanged, and the photo is found in a folder like any other."""
        path = write_jxl(self.tmp / "a.jxl")
        pixels = sm.pixel_digest(path)
        manifest = self.tmp / "manifest.csv"
        self.assertEqual(sm.main([str(self.tmp), "--manifest", str(manifest)]), 0)
        after = sm.read_tags(path)
        self.assertEqual([k for k in after if sm.is_denied(k)], [])
        self.assertEqual(sm.pixel_digest(path), pixels)
        self.assertEqual(after.get("EXIF:IFD0:Make"), "TestMake")
        self.assertIn("EXIF:IFD0:Orientation", after)
        [row] = manifest_rows(manifest)
        self.assertEqual(row["path"].rsplit("/", 1)[-1], "a.jxl")
        removed = row["removed"].split()
        for tag in ["EXIF:GPS:GPSLatitude", "EXIF:ExifIFD:SerialNumber", "XMP:XMP-exif:GPSLongitude",
                    "XMP:XMP-dc:Creator"]:
            self.assertIn(tag, removed)

    def test_a_bare_jxl_codestream_is_left_as_it_is(self):
        """A bare JPEG XL codestream, as all 19 of ML-28's are, has no box to hold metadata: it gets its row, the
        same bytes on both sides."""
        path = write_jxl(self.tmp / "a.jxl", private=False)
        sha = sm.sha256_file(path)
        manifest = self.tmp / "manifest.csv"
        self.assertEqual(sm.main([str(self.tmp), "--manifest", str(manifest)]), 0)
        self.assertEqual(sm.sha256_file(path), sha)
        [row] = manifest_rows(manifest)
        self.assertEqual((row["sha256_before"], row["sha256_after"], row["removed"]), (sha, sha, ""))

    def test_a_jxls_digest_is_at_full_depth(self):
        """ML-28's JPEG XLs are 12-bit; canonicalization reads them at full depth (imagecodecs), so a change below
        the 8 bits Pillow's RGB gives is a pixel difference."""
        import imagecodecs
        a = write_jxl(self.tmp / "a.jxl", private=False, bits=16)
        rgb = imagecodecs.jpegxl_decode(a.read_bytes())
        rgb[3, 3, 0] ^= 1
        b = self.tmp / "b.jxl"
        b.write_bytes(imagecodecs.jpegxl_encode(rgb, lossless=True, bitspersample=16))
        self.assertNotEqual(sm.pixel_digest(a), sm.pixel_digest(b))

    def test_a_jpegs_gain_map_is_no_frame(self):
        """2026-11-11: Pillow read a Pixel 9 Pro's Ultra HDR JPEG as one frame, and as a two-frame MPO once exiftool had
        rewritten its metadata: frames counted that way differ for the same pixels. A JPEG's digest is its primary
        image's; the gain map is compared as bytes, an MPF tag."""
        rng = np.random.default_rng(0)
        primary = Image.fromarray(rng.integers(0, 255, (32, 48, 3), dtype=np.uint8))
        gain = Image.fromarray(rng.integers(0, 255, (8, 12, 3), dtype=np.uint8))
        primary.save(self.tmp / "a.jpg", quality=90)
        primary.save(self.tmp / "b.jpg", format="MPO", save_all=True, append_images=[gain], quality=90)
        self.assertEqual(Image.open(self.tmp / "b.jpg").n_frames, 2)
        self.assertEqual(sm.pixel_digest(self.tmp / "a.jpg"), sm.pixel_digest(self.tmp / "b.jpg"))

    def test_a_gopros_app6_goes(self):
        """ML-44 R7: exiftool cannot edit a GoPro's APP6 (its serial number), only delete the segment."""
        path = insert_after_soi(write_fixture(self.tmp / "a.jpg"), gopro_app6())
        self.assertIn("APP6:GoPro:CameraSerialNumber", sm.read_tags(path))
        self.assert_clean_and_lossless(path)

    def test_every_xmp_segment_goes(self):
        """ML-44 R7: a Canon EOS 100D's edited JPEG holds three XMP segments, each with the serial number. exiftool
        edits XMP only past a minor error (a duplicate property across them), and then merges them into one."""
        path = insert_after_soi(write_fixture(self.tmp / "a.jpg"), xmp_app1(), xmp_app1())
        self.assertIn("XMP:XMP-aux:SerialNumber", sm.read_tags(path))
        self.assert_clean_and_lossless(path)
        self.assertEqual(sm.read_tags(path).get("XMP:XMP-aux:Lens"), "EF-S10-18mm")

    def test_googles_older_hdr_plus_maker_note_and_shot_log_go(self):
        """ML-44 R7: a Pixel 7 Pro's HDR+ maker note is GCamera's HDRPMakerNote, not the Pixel 9 Pro's HdrPlusMakernote,
        and a shot log sits beside it; both go."""
        path = write_fixture(self.tmp / "a.jpg")
        subprocess.run(["exiftool", "-q", "-overwrite_original", "-XMP-GCamera:HDRPMakerNote=abcd",
                        "-XMP-GCamera:ShotLogData=efgh", str(path)], check=True)
        self.assert_clean_and_lossless(path)
        after = sm.read_tags(path)
        for key in ("XMP:XMP-GCamera:HDRPMakerNote", "XMP:XMP-GCamera:ShotLogData"):
            self.assertNotIn(key, after)

    def mpo(self, preview: bool) -> Path:
        """A JPEG with a second image after it in MPF, a VGA preview (a GoPro's) or not (a gain map's place), and the
        fixture's private tags."""
        rng = np.random.default_rng(0)
        primary = Image.fromarray(rng.integers(0, 255, (64, 96, 3), dtype=np.uint8))
        path = self.tmp / "a.jpg"
        primary.save(path, format="MPO", save_all=True, append_images=[primary.resize((48, 32))], quality=90)
        subprocess.run(["exiftool", "-q", "-overwrite_original", *PRIVATE, str(path)], check=True)
        if preview:
            set_mpf_image_type(path, 1, 0x010001)
        return path

    def test_an_mpf_preview_is_cut(self):
        """ML-44 R7: a GoPro's JPEG carries a VGA preview of itself after the photo, which exiftool lists as an MPF
        PreviewImage and does not delete; the trailer it sits in is cut. Its MPF index stays, as every MPF tag."""
        path = self.mpo(preview=True)
        self.assertIn("MPF:MPImage2:PreviewImage", sm.read_tags(path))
        pixels = sm.pixel_digest(path)
        row = sm.strip_one(path, dry_run=False)
        self.assertEqual(row["problems"], [])
        after = sm.read_tags(path)
        self.assertEqual([k for k in after if sm.is_denied(k)], [])
        self.assertEqual(sm.pixel_digest(path), pixels)
        self.assertIn("MPF:MPImage2:PreviewImage", row["removed"].split())

    def test_an_mpf_image_that_is_no_preview_stays(self):
        """The trailer is cut only for a preview: a second MPF image of another type (a Pixel's gain map) stays, byte
        for byte."""
        path = self.mpo(preview=False)
        before = sm.read_tags(path)["MPF:MPImage2:MPImage2"]
        row = sm.strip_one(path, dry_run=False)
        self.assertEqual(row["problems"], [])
        self.assertEqual(sm.read_tags(path)["MPF:MPImage2:MPImage2"], before)

    def test_dry_run_changes_nothing(self):
        path = write_fixture(self.tmp / "a.jpg")
        sha = sm.sha256_file(path)
        row = sm.strip_one(path, dry_run=True)
        self.assertEqual(row["problems"], [])
        self.assertTrue(row["removed"])
        self.assertEqual(sm.sha256_file(path), sha)

    def test_undecodable_aux_image_compared_by_stored_bytes(self):
        """An auxiliary image pillow-heif cannot decode (ML-6 D10) counts by its stored bytes: the strip
        passes, and a changed byte in its coded data changes the digest. The fixture has no auxiliary image,
        so its primary item stands in for one."""
        path = write_fixture(self.tmp / "a.heic")
        primary = sm._heif_meta(path.read_bytes())["primary"]

        class Undecodable:
            def __init__(self, img):
                self._img, self.info = img, {**img.info, "aux": {"urn:test:aux": [primary]}}

            def __array__(self, dtype=None, copy=None):
                return np.asarray(self._img)

            def get_aux_image(self, aux_id):
                raise NotImplementedError("Only 8-bit AUX images are currently supported. Got 10-bit image.")

        heif = SimpleNamespace(open_heif=lambda *a, **k: [Undecodable(i) for i in pillow_heif.open_heif(*a, **k)])
        with mock.patch.object(sm, "pillow_heif", heif), \
                mock.patch.object(sm, "heif_stored_digest", wraps=sm.heif_stored_digest) as stored_digest:
            row = sm.strip_one(path, dry_run=True)
        self.assertEqual(row["problems"], [])
        self.assertIn("EXIF:GPS:GPSLatitude", row["removed"].split())
        self.assertTrue(stored_digest.called)
        stored = sm.heif_stored_digest(path, primary)
        flip_coded_byte(path, primary)
        self.assertNotEqual(sm.heif_stored_digest(path, primary), stored)

    @real_data
    @unittest.skipUnless(IPHONE16.exists(), "the 2026-10-11 iPhone HEIC is not present (dvc pull)")
    def test_iphone16_heic(self):
        """An iPhone 16 Pro Max HEIC with two 10-bit auxiliary images (Apple's style delta map, a grid of 30
        tiles, and its linear thumbnail) loses GPS and its maker notes with every image unchanged; a changed
        byte in the thumbnail, or in one tile of the style map, fails the check."""
        path = self.tmp / IPHONE16.name
        shutil.copyfile(IPHONE16, path)
        subprocess.run(["exiftool", "-q", "-overwrite_original", *PRIVATE[:5], str(path)], check=True)
        row = sm.strip_one(path, dry_run=True)
        self.assertIn("EXIF:GPS:GPSLatitude", row["removed"].split())
        self.assertEqual(row["problems"], [])
        meta = sm._heif_meta(path.read_bytes())
        for item in (97, meta["dimg"][83][5]):
            planted = self.tmp / f"planted_{item}.heic"
            shutil.copyfile(path, planted)
            flip_coded_byte(planted, item)
            self.assertNotEqual(sm.pixel_digest(planted), row["pixel_sha256"], item)

    def test_a_cr3s_canon_maker_notes_are_accepted_but_for_the_blanked(self):
        """ML-28 D6 (2026-11-13): exiftool cannot delete a CR3's maker notes, so a CR3's Canon maker notes are
        accepted, as a RAW's preview is, but for the six that identify the camera, the shot or the region, which
        must be blank. In another RAW, maker notes are still denied."""
        settings = {"MakerNotes:Canon:FocusMode": "One-shot AF", "MakerNotes:Track4:CameraTemperature": "20 C"}
        blank = {"MakerNotes:Canon:InternalSerialNumber": "", "MakerNotes:Canon:OwnerName": "",
                 "MakerNotes:Canon:TimeZone": "+00:00", "MakerNotes:Canon:TimeZoneCity": "(not set)",
                 "MakerNotes:Canon:DaylightSavings": "Off"}
        tags = {**settings, **blank}
        self.assertEqual(sm.compare(tags, tags, ".CR3")[1], [])
        self.assertEqual(len(sm.compare(tags, tags, ".dng")[1]), len(tags))
        for key, value in [("MakerNotes:Canon:InternalSerialNumber", "GJ1"), ("MakerNotes:Canon:OwnerName", "A"),
                           ("MakerNotes:Canon:TimeZone", "+01:00"), ("MakerNotes:Canon:TimeZoneCity", "London"),
                           ("MakerNotes:Canon:DaylightSavings", "On"),
                           ("MakerNotes:Canon:ImageUniqueID", "0123456789abcdef0123456789abcdef")]:
            after = {**tags, key: value}
            self.assertEqual(sm.compare(after, after, ".cr3")[1], [f"deny-listed tag survived: {key}"], key)

    @real_data
    @unittest.skipUnless(CR3.exists(), "the 2026-11-13 CR3s are not present (dvc pull)")
    def test_canon_cr3(self):
        """A Canon EOS 90D CR3 (ML-28 D6) loses its Exif serials and GPS, and its six identifying Canon maker-note
        tags are blanked; its sensor data and rendering are unchanged, its other maker notes and its preview stay,
        noted, and its chunk offsets may move."""
        path = self.tmp / CR3.name
        shutil.copyfile(CR3, path)
        # The dataset's CR3s are stripped: give the copy identifying values back first (none of them the owner's).
        subprocess.run(["exiftool", "-q", "-overwrite_original", "-SerialNumber=SN123", "-GPSLatitude=48.1",
                        "-GPSLatitudeRef=N", "-MakerNotes:InternalSerialNumber=GJ123", "-MakerNotes:OwnerName=Someone",
                        "-MakerNotes:TimeZone#=-600", "-MakerNotes:TimeZoneCity#=1", "-MakerNotes:DaylightSavings#=60",
                        "-MakerNotes:ImageUniqueID=0123456789abcdef0123456789abcdef", str(path)], check=True)
        row = sm.strip_one(path, dry_run=True)
        self.assertEqual(row["problems"], [])
        removed = row["removed"].split()
        for tag in ["EXIF:ExifIFD:SerialNumber", "EXIF:GPS:GPSLatitude", "MakerNotes:Canon:InternalSerialNumber",
                    "MakerNotes:Canon:OwnerName", "MakerNotes:Canon:TimeZone", "MakerNotes:Canon:TimeZoneCity",
                    "MakerNotes:Canon:DaylightSavings", "MakerNotes:Canon:ImageUniqueID"]:
            self.assertIn(tag, removed)
        self.assertIn("RAW preview image stays (owner, 2026-10-05)", row["notes"])
        self.assertIn("Canon maker notes stay, the six identifying tags blanked (ML-28 D6)", row["notes"])

    @real_data
    @unittest.skipUnless(DNG.exists(), "the Pixel 9 Pro DNG is not present (dvc pull)")
    def test_pixel_dng(self):
        """A Pixel DNG loses GPS and its artist with its sensor data and rendering unchanged. Its IFD0
        preview is image data exiftool cannot remove; the owner keeps it (2026-10-05), so it is noted, not
        failed -- and nothing else deny-listed may stay."""
        path = self.tmp / DNG.name
        shutil.copyfile(DNG, path)
        # The dataset's DNGs are stripped since 2026-10-05: give the copy GPS and an artist back first.
        subprocess.run(["exiftool", "-q", "-overwrite_original", *PRIVATE[:5], str(path)], check=True)
        row = sm.strip_one(path, dry_run=True)
        self.assertIn("EXIF:GPS:GPSLatitude", row["removed"].split())
        self.assertEqual(row["problems"], [])
        self.assertEqual(row["notes"], ["RAW preview image stays (owner, 2026-10-05)"])


@unittest.skipUnless(HAVE_EXIFTOOL, "exiftool is not installed (libimage-exiftool-perl)")
class TestRun(unittest.TestCase):
    """ML-14 P2: a run over several photos, one at a time (--jobs 1: a mock does not reach a spawned worker). An exception is a failing row (D5), the resume check
    comes before any work (D6), and each good row is in the manifest as soon as its photo is done (D10)."""

    @classmethod
    def setUpClass(cls):
        cls.fixture_dir = Path(tempfile.mkdtemp())
        cls.addClassCleanup(shutil.rmtree, cls.fixture_dir)
        cls.fixture = write_fixture(cls.fixture_dir / "fixture.jpg")

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)
        (self.tmp / "photos").mkdir()
        self.photos = [Path(shutil.copyfile(self.fixture, self.tmp / "photos" / f"{c}.jpg")) for c in "abc"]
        self.manifest = self.tmp / "manifest.csv"

    def test_an_exception_is_a_failing_row_and_the_run_goes_on(self):
        real, b = sm.strip_one, self.photos[1]
        sha = sm.sha256_file(b)

        def strip_one(path, *args):
            if path == b:
                raise sm.StripError("exiftool could not read b.jpg")
            return real(path, *args)

        with mock.patch.object(sm, "strip_one", strip_one):
            code, out = run_main(str(self.tmp / "photos"), "--manifest", str(self.manifest), "--jobs", "1")
        self.assertEqual(code, 1)
        self.assertIn("b.jpg: FAIL error: StripError: exiftool could not read b.jpg", out)
        self.assertEqual([Path(r["path"]).name for r in manifest_rows(self.manifest)], ["a.jpg", "c.jpg"])
        self.assertEqual(sm.sha256_file(b), sha)

    def test_a_changed_manifest_photo_stops_the_run_before_any_work(self):
        a, b, c = self.photos
        self.assertEqual(run_main(str(c), "--manifest", str(self.manifest))[0], 0)
        c.write_bytes(c.read_bytes() + b"changed")             # no longer the recorded sha256_after
        manifest, shas = self.manifest.read_bytes(), [sm.sha256_file(p) for p in (a, b)]
        self.assertEqual(run_main(str(self.tmp / "photos"), "--manifest", str(self.manifest))[0], 1)
        self.assertEqual([sm.sha256_file(p) for p in (a, b)], shas)
        self.assertEqual(self.manifest.read_bytes(), manifest)

    def test_an_interrupted_run_keeps_the_rows_of_the_photos_done(self):
        real, c = sm.strip_one, self.photos[2]

        def strip_one(path, *args):
            if path == c:
                raise KeyboardInterrupt
            return real(path, *args)

        sha = sm.sha256_file(c)
        with mock.patch.object(sm, "strip_one", strip_one):
            code, out = run_main(str(self.tmp / "photos"), "--manifest", str(self.manifest), "--jobs", "1")
        self.assertEqual(code, 130)
        self.assertIn("STOPPED by Ctrl-C: 1 of 3 photos not done", out)
        rows = manifest_rows(self.manifest)
        self.assertEqual([Path(r["path"]).name for r in rows], ["a.jpg", "b.jpg"])
        self.assertEqual([r["sha256_after"] for r in rows], [sm.sha256_file(p) for p in self.photos[:2]])
        self.assertEqual(sm.sha256_file(c), sha)

    def test_a_new_manifests_start_time_is_the_runs_start(self):
        start = datetime(2026, 10, 30, 10, 0, 0, tzinfo=timezone.utc)
        clock = [start]
        real = sm.strip_one

        def strip_one(*args):                                   # each photo takes an hour on this clock
            clock[0] += timedelta(hours=1)
            return real(*args)

        fake = SimpleNamespace(now=lambda tz=None: clock[0])
        with mock.patch.object(sm, "datetime", fake), mock.patch.object(sm, "strip_one", strip_one):
            self.assertEqual(run_main(str(self.photos[0]), "--manifest", str(self.manifest))[0], 0)
        self.assertIn("# started 2026-10-30T10:00:00+00:00", self.manifest.read_text().splitlines())

    def test_a_run_with_no_good_row_writes_no_manifest(self):
        with mock.patch.object(sm, "DELETE_ARGS", sm.DELETE_ARGS + ["-ifd0:orientation="]):
            code, out = run_main(str(self.photos[0]), "--manifest", str(self.manifest))
        self.assertEqual(code, 1)
        self.assertIn("kept field lost", out)
        self.assertFalse(self.manifest.exists())



@unittest.skipUnless(HAVE_EXIFTOOL, "exiftool is not installed (libimage-exiftool-perl)")
class TestMemoryCeiling(unittest.TestCase):
    """ML-14 P3, D13 (a): a photo whose decode would need more memory than the budget fails before it is
    decoded, its original untouched, rather than run the machine out of memory."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)

    def test_a_photo_above_the_ceiling_fails_untouched(self):
        path, manifest = write_fixture(self.tmp / "a.jpg"), self.tmp / "manifest.csv"
        sha = sm.sha256_file(path)
        with mock.patch.object(sm, "pixel_digest", side_effect=AssertionError("decoded")):
            code, out = run_main(str(path), "--manifest", str(manifest), "--max-memory", "0.00001")
        self.assertEqual(code, 1)
        self.assertRegex(out, r"a\.jpg: FAIL too big: about [0-9.e-]+ GB to decode, budget 1e-05 GB \(--max-memory\)")
        self.assertEqual(sm.sha256_file(path), sha)
        self.assertFalse(manifest.exists())

    def test_estimate_per_format(self):
        """Measured on 2026-10-30 (ML-14 P3), peak memory above the imports: 10 bytes per pixel for a JPEG,
        12 for an RGBA PNG, 11 for a HEIC, 13 for a DNG; 2026-11-11, 10.0 for a GIF (the owner's 12.5 MP one); 2026-11-13,
        4.8 for a JPEG XL (the owner's 32.5 MP 12-bit ones, ML-28). The
        estimate must not be below any of them."""
        pixels = 64 * 96
        im = Image.fromarray(np.zeros((64, 96, 4), np.uint8))
        im.save(self.tmp / "a.png")
        for path, at_least in [(write_fixture(self.tmp / "a.jpg"), 10), (self.tmp / "a.png", 12),
                               (write_fixture(self.tmp / "a.heic"), 11), (write_gif(self.tmp / "a.gif"), 10),
                               (write_jxl(self.tmp / "a.jxl"), 5)]:
            self.assertGreaterEqual(sm.estimate_decode_bytes(path), at_least * pixels, path.name)
            self.assertLess(sm.estimate_decode_bytes(path), 16 * pixels, path.name)

    @real_data
    @unittest.skipUnless(DNG.exists(), "the Pixel 9 Pro DNG is not present (dvc pull)")
    def test_estimate_of_a_dng_is_from_its_output_size(self):
        import rawpy
        with rawpy.imread(str(DNG)) as raw:
            pixels = raw.sizes.width * raw.sizes.height
        self.assertGreaterEqual(sm.estimate_decode_bytes(DNG), 13 * pixels)
        self.assertLess(sm.estimate_decode_bytes(DNG), 16 * pixels)

    @real_data
    @unittest.skipUnless(GALAXY_200MP.exists(), "the 2026-10-28 200 MP photo is not present (dvc pull)")
    def test_estimate_of_the_200_mp_photo_covers_its_measured_peak(self):
        self.assertGreaterEqual(sm.estimate_decode_bytes(GALAXY_200MP), 1.95e9)   # measured 2026-10-30



@unittest.skipUnless(HAVE_EXIFTOOL, "exiftool is not installed (libimage-exiftool-perl)")
class TestPool(unittest.TestCase):
    """ML-14 P4: several photos at once on spawned workers. A mock does not reach a spawned worker, so every
    behaviour checked in a worker is a real file's."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)

    def mixed_set(self, folder: Path, real: tuple[Path, ...] = ()) -> Path:
        """JPEG and HEIC fixtures with private tags, an already clean JPEG, a truncated JPEG that fails, and the
        `real` photos with private tags added back."""
        folder.mkdir()
        whole = write_fixture(folder / "a.jpg").read_bytes()
        (folder / "a2.jpg").write_bytes(whole[:len(whole) // 2])         # decodes no further than its middle
        write_fixture(folder / "b.heic")
        Image.fromarray(np.random.default_rng(1).integers(0, 255, (48, 64, 3), dtype=np.uint8)).save(folder / "c.jpg")
        for photo in real:
            shutil.copyfile(photo, folder / photo.name)
            subprocess.run(["exiftool", "-q", "-overwrite_original", *PRIVATE[:5], str(folder / photo.name)], check=True)
        return folder

    def run_on(self, folder: Path, *argv: str) -> tuple[int, str, list[dict], dict[str, str]]:
        """main's exit code, output and manifest rows with `folder` taken out, and each photo's sha256 by name."""
        manifest = folder.with_suffix(".csv")
        code, out = run_main(str(folder), *(["--dry-run"] if "--dry-run" in argv else ["--manifest", str(manifest)]),
                             *[a for a in argv if a != "--dry-run"])
        rows = manifest_rows(manifest) if manifest.exists() else []
        for r in rows:
            r["path"] = Path(r["path"]).name
        return (code, out.replace(str(folder), "<dir>"), rows,
                {p.name: sm.sha256_file(p) for p in sorted(folder.iterdir())})

    def assert_parallel_matches_serial(self, real: tuple[Path, ...] = ()):
        photos = self.mixed_set(self.tmp / "photos", real)
        for mode in ([], ["--dry-run"]):
            with self.subTest(mode=mode):
                runs = []
                for jobs in ("1", "3"):
                    folder = self.tmp / f"jobs{jobs}{''.join(mode)}"
                    shutil.copytree(photos, folder)
                    runs.append(self.run_on(folder, "--jobs", jobs, *mode))
                serial, parallel = runs
                self.assertEqual(parallel, serial)
                self.assertEqual(serial[0], 1)
                self.assertIn("a2.jpg: FAIL error: OSError: image file is truncated", serial[1])
                self.assertEqual(serial[1].count("\n[") + serial[1].startswith("["), 4 + len(real))
                self.assertEqual([r["path"] for r in serial[2]], [] if mode else sorted(set(serial[3]) - {"a2.jpg"}))

    @real_data
    def test_a_parallel_run_matches_a_serial_one(self):
        self.assert_parallel_matches_serial()

    @real_data
    @unittest.skipUnless(DNG.exists() and IPHONE16.exists(), "the DNG and iPhone HEIC are not present (dvc pull)")
    def test_a_parallel_run_matches_a_serial_one_on_real_photos(self):
        self.assert_parallel_matches_serial((DNG, IPHONE16))

    def test_the_default_jobs(self):
        """D15 (owner, 2026-10-30): min(CPU cores, 10, GB of memory and swap free at the start)."""
        photo = self.tmp / "clean.jpg"                         # nothing to strip: the short path
        Image.fromarray(np.zeros((8, 8, 3), np.uint8)).save(photo)
        for cores, memory, swap, jobs in [(12, 6.8, 10.0, 10), (4, 6.8, 10.0, 4), (12, 2.5, 0.5, 3), (12, 0.2, 0.0, 1)]:
            with self.subTest(cores=cores, memory=memory, swap=swap), \
                    mock.patch.object(sm.os, "cpu_count", return_value=cores), \
                    mock.patch.object(sm, "available_memory", return_value=int(memory * 1e9)), \
                    mock.patch.object(sm, "free_swap", return_value=int(swap * 1e9)), \
                    redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()) as err:
                sm.main([str(photo), "--dry-run", "--max-memory", "8"])
            self.assertIn(f"(--jobs {jobs})", err.getvalue())

    @real_data
    def test_an_exception_in_a_worker_is_a_failing_row(self):
        photos = self.mixed_set(self.tmp / "photos")
        sha = sm.sha256_file(photos / "a2.jpg")
        code, out, rows, _ = self.run_on(photos, "--jobs", "2")
        self.assertEqual(code, 1)
        self.assertRegex(out, r"<dir>/a2\.jpg: FAIL error: OSError: image file is truncated")
        self.assertEqual([r["path"] for r in rows], ["a.jpg", "b.heic", "c.jpg"])
        self.assertEqual(sm.sha256_file(photos / "a2.jpg"), sha)

    @real_data
    def test_a_ctrl_c_leaves_every_stripped_photo_with_its_row(self):
        """D4: a Ctrl-C at a terminal reaches the whole process group; the workers ignore it, the run cancels the
        photos not started, waits for those in progress and writes every row done."""
        photos, manifest = self.tmp / "photos", self.tmp / "manifest.csv"
        photos.mkdir()
        fixture = write_fixture(self.tmp / "fixture.jpg")
        for i in range(12):
            shutil.copyfile(fixture, photos / f"{i:02}.jpg")
        original = sm.sha256_file(fixture)
        cmd = [sys.executable, "-m", "coffeecv.strip_metadata", str(photos), "--manifest", str(manifest), "--jobs", "2"]
        proc = subprocess.Popen(cmd, cwd=REPO_ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                start_new_session=True)
        self.addCleanup(lambda: proc.poll() is None and os.killpg(proc.pid, signal.SIGKILL))
        self.assertTrue(proc.stdout.readline().startswith("[1/12] "))
        os.killpg(proc.pid, signal.SIGINT)
        out, err = proc.communicate(timeout=60)
        self.assertEqual(proc.returncode, 130, err)
        self.assertIn("stopping: waiting for the", err)
        self.assertIn("STOPPED by Ctrl-C", out)
        self.assertNotIn("FAIL", out)                          # the photos in progress finished, exiftool too
        rows = {Path(r["path"]).name: r for r in manifest_rows(manifest)}
        changed = {p.name for p in photos.iterdir() if sm.sha256_file(p) != original}
        self.assertEqual(set(rows), changed)
        self.assertLess(len(changed), 12)                       # the Ctrl-C did stop the run
        for name, r in rows.items():
            self.assertEqual(r["sha256_after"], sm.sha256_file(photos / name), name)
        self.assertEqual([p.name for p in photos.iterdir() if p.name.startswith(".")], [])
        # A rerun leaves the photos done alone and strips the rest.
        done = len(rows)
        self.assertEqual(run_main(str(photos), "--manifest", str(manifest), "--jobs", "2")[0], 0)
        rows = manifest_rows(manifest)
        self.assertEqual(sorted(Path(r["path"]).name for r in rows), [f"{i:02}.jpg" for i in range(12)])
        self.assertEqual(sum(1 for line in manifest.read_text().splitlines() if line.startswith("# started")), 1)
        self.assertEqual(len(rows) - done, 12 - done)
        self.assertTrue(all(sm.sha256_file(photos / Path(r["path"]).name) == r["sha256_after"] for r in rows))

if __name__ == "__main__":
    unittest.main()
