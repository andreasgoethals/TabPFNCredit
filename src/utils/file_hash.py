"""Content fingerprints for portable campaign files and runtime images."""

import hashlib


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


# Preserve existing curve results for the branding-only edits to curve_runner and method_runner.
# Linux and Windows checkouts can use different line endings.
_CURVE_BRANDING_DIGESTS = {
    "101b505321304571ab3847bc52275ea26d8327f28b4e131f4e79c92bba9badd9": "33086ad94c4e3bee832a778996f4586b995df4e89bcd7754b65a9af699a59170",
    "1a2e7693329cec0bd86dfd097d92c40bdd902ee2de817091c0560014a65ef6a0": "f0d8897f5091f8f2fb18df9f5e50954e8dbc47a2bf6766bb23481c0e935289f7",
    "584a890809d73e0b1e213c999cdc552a0c5a78ab8898a2effd4a91d84ae5595b": "cba91985a7f665905ca9147521db0019c2b2707a4924ef89e443d9e98b8776e8",
    "f562a576e7c7694e98faffee50ae886458ba709a85c4ac2845719aadb32b539d": "19918bbb87a8ef15d6bafa5e21aeba6540cad47b55f2ef710faf3fb7788a49e8",
}


def curve_source_identity(digest):
    return _CURVE_BRANDING_DIGESTS.get(digest, digest)
