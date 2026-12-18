"""Common checks on private identifiers before preparing a site file."""

from analyze import require

UNITS = {
    "alpha": "pc-a",
    "beta": "pc-b",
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
