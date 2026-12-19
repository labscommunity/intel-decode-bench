"""Common checks on private identifiers before preparing a site file."""

from pathlib import PurePosixPath
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from analyze import require

UNITS = {
    "alpha": "panther-lake-1",
    "beta": "panther-lake-2",
    "lunar": "lunar",
    "h100": "h100",
    "b200": "b200",
    "gh200": "gh200",
    "rtx6000": "rtx6000",
}


def assert_private_details_absent(s):
    lower = s.lower()
    for flag in (
        "/users/",
        "/home/",
        "c:\\users",
        "@localhost",
        "127.0.0.1",
        "192.168.",
        "intel-decode-bench",
        "planning brief",
        "output_sha256",
        "input_ids_sha256",
        "token_us",
        "prompt_token_ids",
        "service byte",
        "private",
        "bearer ",
        "api_key",
        "ssh-ed25519",
        "nova lake",
        "node_id=",
        "alpha",
        "beta",
    ):
        require(flag not in lower, "review site preview for " + flag)


def write_archive(output, entries, *, allow_empty=False):
    """Create a deterministic review archive and compare every extracted byte in memory."""
    require(allow_empty or entries, "empty review archive")
    with ZipFile(output, "w") as z:
        for path, blob in sorted(entries.items()):
            parts = PurePosixPath(path)
            require(
                not parts.is_absolute() and ".." not in parts.parts and "\\" not in path,
                "unsafe review path",
            )
            entry = ZipInfo(path)
            entry.compress_type = ZIP_DEFLATED
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            z.writestr(entry, blob)
    with ZipFile(output) as z:
        require(z.namelist() == sorted(entries), "review archive list")
        for path, blob in entries.items():
            require(z.read(path) == blob, "review archive content")
