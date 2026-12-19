"""Secret masking rule: one switch, one shape rule, rules only, idempotent."""
from __future__ import annotations

import base64

import pytest

from severian.application.secretmask import (
    PLACEHOLDER,
    SECRET_MASK_SWITCH,
    mask_secrets,
    secret_masking_enabled,
)

_ALPHABET = "AbCdEfGhIjKlMnOpQrStUvWxYz0123456789"
_UPPER = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"


def _body(length: int, seed: int) -> str:
    return "".join(_ALPHABET[(seed * 7 + index * 13) % len(_ALPHABET)] for index in range(length))


def _upper(length: int, seed: int) -> str:
    return "".join(_UPPER[(seed * 5 + index * 11) % len(_UPPER)] for index in range(length))


def _bot_first_part(seed: int) -> str:
    """First part of a bot token: the unpadded base64 of a numeric bot id."""
    return base64.b64encode(f"{1000000000000000000 + seed * 7919}".encode()).decode().rstrip("=")


def _case(kind: str) -> tuple[str, str]:
    """Return (planted value, expected shape name) for one owned shape."""
    seeds = {
        "sk-proj": 1, "sk-ant": 2, "sk-or": 3, "sk": 4,
        "ghp": 5, "gho": 6, "ghu": 7, "ghs": 8, "ghr": 9, "github_pat": 10,
        "aws": 11, "google": 12, "slack": 13, "hf": 14, "gitlab": 15,
        "npm": 16, "pypi": 17, "discord": 18, "bearer": 19, "jwt": 20, "private-key": 21,
    }
    seed = seeds[kind]
    if kind in {"sk-proj", "sk-ant", "sk-or", "sk"}:
        return f"{kind}-{_body(32, seed)}", kind
    if kind in {"ghp", "gho", "ghu", "ghs", "ghr"}:
        return f"{kind}_{_body(36, seed)}", "github"
    if kind == "github_pat":
        return f"github_pat_{_body(22, seed)}_{_body(59, seed + 1)}", "github"
    if kind == "aws":
        return "AKIA" + _upper(16, seed), "aws"
    if kind == "google":
        return "AIza" + _body(35, seed), "google"
    if kind == "slack":
        return "xoxb-" + _body(24, seed), "slack"
    if kind == "hf":
        return "hf_" + _body(34, seed), "hf"
    if kind == "gitlab":
        return "glpat-" + _body(24, seed), "gitlab"
    if kind == "npm":
        return "npm_" + _body(36, seed), "npm"
    if kind == "pypi":
        return "pypi-AgEI" + _body(40, seed), "pypi"
    if kind == "discord":
        return f"{_bot_first_part(seed)}.{_body(6, seed + 1)}.{_body(38, seed + 2)}", "discord"
    if kind == "bearer":
        return "Bearer " + _body(48, seed), "bearer"
    if kind == "jwt":
        return f"eyJ{_body(20, seed)}.{_body(20, seed + 1)}.{_body(20, seed + 2)}", "jwt"
    if kind == "private-key":
        return (
            "-----BEGIN RSA PRIVATE KEY-----\n"
            f"{_body(64, seed)}\n"
            f"{_body(64, seed + 1)}\n"
            "-----END RSA PRIVATE KEY-----"
        ), "private-key"
    raise ValueError(kind)


_KINDS = [
    "sk-proj", "sk-ant", "sk-or", "sk",
    "ghp", "gho", "ghu", "ghs", "ghr", "github_pat",
    "aws", "google", "slack", "hf", "gitlab", "npm", "pypi",
    "discord", "bearer", "jwt", "private-key",
]


def test_switch_is_off_by_default() -> None:
    assert SECRET_MASK_SWITCH == "SEVERIAN_MASK_SECRETS"
    assert secret_masking_enabled({}) is False
    assert secret_masking_enabled() is False


@pytest.mark.parametrize("value", ["1", "true", "TRUE", "yes", "on", "ON"])
def test_switch_on_values(value: str) -> None:
    assert secret_masking_enabled({SECRET_MASK_SWITCH: value}) is True


@pytest.mark.parametrize("value", ["", "0", "false", "no", "off", "maybe"])
def test_switch_off_values(value: str) -> None:
    assert secret_masking_enabled({SECRET_MASK_SWITCH: value}) is False


@pytest.mark.parametrize("kind", _KINDS)
def test_each_shape_is_replaced_and_idempotent(kind: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(SECRET_MASK_SWITCH, "1")
    value, shape = _case(kind)
    text = f"before {value} after"
    shapes: list[str] = []
    masked = mask_secrets(text, shapes=shapes)
    if value in masked:
        raise AssertionError(f"{kind}: planted value survived masking")
    if PLACEHOLDER not in masked:
        raise AssertionError(f"{kind}: placeholder missing")
    if kind == "bearer":
        assert masked == f"before Bearer {PLACEHOLDER} after"
    else:
        assert masked == f"before {PLACEHOLDER} after"
    assert shapes == [shape]
    assert mask_secrets(masked) == masked


@pytest.mark.parametrize("kind", _KINDS)
def test_switch_unset_returns_the_exact_text(kind: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(SECRET_MASK_SWITCH, raising=False)
    value, _shape = _case(kind)
    text = f"before {value} after"
    shapes: list[str] = []
    assert mask_secrets(text, shapes=shapes) is text
    assert shapes == []


def test_every_off_value_is_byte_identical() -> None:
    for value in ("", "0", "false", "off", "no", "maybe"):
        monkeypatch = pytest.MonkeyPatch()
        monkeypatch.setenv(SECRET_MASK_SWITCH, value)
        text = "my key is sk-AbCdEfGhIjKlMnOpQrStUvWxYz0123456789"
        try:
            assert mask_secrets(text) == text
        finally:
            monkeypatch.undo()


def test_multiple_matches_and_shapes_are_reported_once() -> None:
    key_one, _ = _case("sk-proj")
    key_two, _ = _case("aws")
    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setenv(SECRET_MASK_SWITCH, "1")
    try:
        shapes: list[str] = []
        masked = mask_secrets(f"A {key_one} B {key_two} C {key_one} D", shapes=shapes)
    finally:
        monkeypatch.undo()
    assert masked.count(PLACEHOLDER) == 3
    assert key_one not in masked and key_two not in masked
    assert shapes == ["sk-proj", "aws"]


@pytest.mark.parametrize(
    "text",
    [
        "commit 0123456789abcdef0123456789abcdef01234567 is clean",
        "file sha256 " + "9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08",
        "id 123e4567-e89b-12d3-a456-426614174000 is a UUID",
        "short sk-not-a-key and AKIA1234 and AIza12345 and xoxb-1234",
        "Bearer short and eyJshort.eyJshort.eyJshort",
        "-----BEGIN PUBLIC KEY-----\nnot a private key\n-----END PUBLIC KEY-----",
    ],
)
def test_hashes_uuids_and_lookalikes_are_not_matched(text: str) -> None:
    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setenv(SECRET_MASK_SWITCH, "1")
    try:
        shapes: list[str] = []
        assert mask_secrets(text, shapes=shapes) == text
        assert shapes == []
    finally:
        monkeypatch.undo()


def test_private_key_block_is_replaced_as_a_whole(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(SECRET_MASK_SWITCH, "1")
    value, _shape = _case("private-key")
    masked = mask_secrets(f"prefix\n{value}\nsuffix")
    assert masked == f"prefix\n{PLACEHOLDER}\nsuffix"
    assert "BEGIN RSA PRIVATE KEY" not in masked and "END RSA PRIVATE KEY" not in masked


def test_bearer_token_after_bearer_keeps_the_verb(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(SECRET_MASK_SWITCH, "1")
    phrase, _shape = _case("bearer")
    masked = mask_secrets(f"Authorization: {phrase}")
    assert masked == f"Authorization: Bearer {PLACEHOLDER}"


# ---- fix round 1, item 1: Bearer followed by any whitespace, any case ----------------------------------------

@pytest.mark.parametrize(
    ("sep", "word"),
    [
        ("  ", "Bearer"), ("\t", "Bearer"), ("\n", "Bearer"), (" \r\n  ", "Bearer"),
        (" ", "BeArEr"), ("  ", "BEARER"), ("\t", "bearer"),
    ],
)
def test_bearer_with_any_whitespace_and_any_case_is_masked(
    sep: str, word: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(SECRET_MASK_SWITCH, "1")
    token = _body(48, 19)
    shapes: list[str] = []
    masked = mask_secrets(f"Authorization: {word}{sep}{token} done", shapes=shapes)
    assert masked == f"Authorization: {word}{sep}{PLACEHOLDER} done"
    assert shapes == ["bearer"]
    assert mask_secrets(masked) == masked


# ---- fix round 1, item 2: private-key block with no END line ---------------------------------------------------

_PK_BODY = "\n".join(_body(64, seed) for seed in range(30, 36))


@pytest.mark.parametrize("label", ["RSA PRIVATE KEY", "PRIVATE KEY", "OPENSSH PRIVATE KEY", "EC PRIVATE KEY"])
def test_private_key_without_end_line_is_masked_to_the_end_of_text(
    label: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(SECRET_MASK_SWITCH, "1")
    shapes: list[str] = []
    masked = mask_secrets(f"keep this\n-----BEGIN {label}-----\n{_PK_BODY}", shapes=shapes)
    assert masked == f"keep this\n{PLACEHOLDER}"
    assert shapes == ["private-key"]
    assert mask_secrets(masked) == masked


def test_truncated_private_key_masks_only_to_its_own_end_line_when_present(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(SECRET_MASK_SWITCH, "1")
    block = f"-----BEGIN RSA PRIVATE KEY-----\n{_PK_BODY}\n-----END RSA PRIVATE KEY-----"
    assert mask_secrets(f"a\n{block}\nb") == f"a\n{PLACEHOLDER}\nb"


def test_public_key_block_without_end_is_still_left_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(SECRET_MASK_SWITCH, "1")
    text = f"-----BEGIN PUBLIC KEY-----\n{_PK_BODY}"
    assert mask_secrets(text) == text


# ---- fix round 1, item 3: prefixed shapes in use on this machine -----------------------------------------------

_NEW_SHAPES = {
    "tvly": ("tvly-", 53, "-"),
    "nvapi": ("nvapi-", 64, ""),
    "msy": ("msy_", 36, ""),
    "pio": ("pio_", 64, "-_"),
    "cfut": ("cfut_", 48, ""),
    "cfk": ("cfk_", 48, ""),
    "gocspx": ("GOCSPX-", 28, ""),
}


def _new_value(shape: str, seed: int = 40) -> str:
    prefix, length, _extra = _NEW_SHAPES[shape]
    return prefix + _body(length, seed)


@pytest.mark.parametrize("shape", sorted(_NEW_SHAPES))
def test_new_prefixed_shape_is_replaced_and_idempotent(shape: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(SECRET_MASK_SWITCH, "1")
    value = _new_value(shape)
    shapes: list[str] = []
    masked = mask_secrets(f"key={value}; next", shapes=shapes)
    assert masked == f"key={PLACEHOLDER}; next"
    assert shapes == [shape]
    assert mask_secrets(masked) == masked


@pytest.mark.parametrize("shape", sorted(_NEW_SHAPES))
def test_new_prefixed_shape_off_is_byte_identical(shape: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(SECRET_MASK_SWITCH, raising=False)
    text = f"key={_new_value(shape)}; next"
    assert mask_secrets(text) is text


@pytest.mark.parametrize(
    "text",
    [
        "tvly-short and nvapi-short and msy_short and pio_short and cfut_short and cfk_short and GOCSPX-short",
        "the helper pio_state_machine_handler_for_the_pipeline_stage is a name",
        "variable msy_configuration_object_name_with_underscores",
        "tvly-search-results-with-a-very-long-descriptive-slug-name",
        "nvapi-documentation-reference-page-for-the-service",
        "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ithout-digits",
        "xcfut_" + "aB3dE5gH7jK9mN1pQ3sT5vW7yZ9bD1fH3jL5nP7rT9vX1zB3",
        "prefix-tvly-" + "aB3dE5gH7jK9mN1pQ3sT5vW7yZ9bD1fH3jL5nP7rT9vX",
        "cfk_" + "0123456789" * 3,
    ],
)
def test_new_prefixed_shapes_do_not_match_lookalikes(text: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(SECRET_MASK_SWITCH, "1")
    shapes: list[str] = []
    assert mask_secrets(text, shapes=shapes) == text
    assert shapes == []


# ---- fix round 1, item 4: 'bearer' followed by an ordinary long word is prose, not a token ---------------------

@pytest.mark.parametrize(
    "text",
    [
        "the bearer authentication-documentation-page is long",
        "Bearer authentication.documentation.reference",
        "bearer\nconfigurationmanagementsystem",
        "A Bearer  internationalisation-and-localisation",
        "the bearer of this letter ABCDEFGHIJKLMNOPQRSTUVWXYZ is named",
    ],
)
def test_bearer_followed_by_prose_is_not_masked(text: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(SECRET_MASK_SWITCH, "1")
    shapes: list[str] = []
    assert mask_secrets(text, shapes=shapes) == text
    assert shapes == []


@pytest.mark.parametrize(
    "token", ["a1b2c3d4e5f6a7b8c9d0e1f2", "0123456789abcdef0123456789abcdef", "Zm9vYmFy.1234abcd-+/=XYZ"]
)
def test_bearer_tokens_with_a_letter_and_a_digit_still_match(token: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(SECRET_MASK_SWITCH, "1")
    assert mask_secrets(f"Bearer {token}") == f"Bearer {PLACEHOLDER}"


# ---- fix round 1, item 5: the Discord shape needs a first part that is the base64 of a numeric bot id -------------

def _discord_token(bot_id: str, seed: int = 50) -> str:
    first = base64.b64encode(bot_id.encode()).decode().rstrip("=")
    return f"{first}.{_body(6, seed)}.{_body(38, seed + 1)}"


@pytest.mark.parametrize(
    "bot_id", ["12345678901234567", "123456789012345678", "1234567890123456789", "12345678901234567890"]
)
def test_discord_token_with_a_numeric_bot_id_is_masked(bot_id: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(SECRET_MASK_SWITCH, "1")
    token = _discord_token(bot_id)
    shapes: list[str] = []
    masked = mask_secrets(f"token {token} end", shapes=shapes)
    assert masked == f"token {PLACEHOLDER} end"
    assert shapes == ["discord"]


@pytest.mark.parametrize(
    "text",
    [
        "host internal-service-prod.github.ConfigurationManagerFactoryImpl1234",
        "see organisation_service_layer.method.ConfigurationManagerFactoryImpl1234567",
        "api-gateway-internal-prod.abcdef.ghijklmnopqrstuvwxyzABCDEFGHIJK",
        "com.example.application.service.SomeVeryLongClassNameForTheHandler.method.ConfigurationManagerFactoryImpl",
        "MTIzNDU2Nzg5MDEyMzQ1Njc4.abcdef.too-short-third",
    ],
)
def test_dotted_names_are_not_discord_tokens(text: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(SECRET_MASK_SWITCH, "1")
    shapes: list[str] = []
    assert mask_secrets(text, shapes=shapes) == text
    assert shapes == []


def test_first_part_that_is_base64_of_a_non_number_is_not_a_discord_token(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(SECRET_MASK_SWITCH, "1")
    first = base64.b64encode(b"hostname-of-the-server").decode().rstrip("=")
    text = f"{first}.{_body(6, 3)}.{_body(38, 4)}"
    assert mask_secrets(text) == text


def test_first_part_starting_like_a_bot_id_but_not_all_digits_is_not_a_discord_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(SECRET_MASK_SWITCH, "1")
    for decoded in ("1234567890123456789x", "12345678901234x678", "1234567890123456789 "):
        first = base64.b64encode(decoded.encode()).decode().rstrip("=")
        assert first[0] in "MNO"
        text = f"{first}.{_body(6, 3)}.{_body(38, 4)}"
        assert mask_secrets(text) == text


@pytest.mark.parametrize(
    "text",
    [
        "bearer 123456789012345678901234567890",
        "Bearer\t0000000000000000000000000",
    ],
)
def test_bearer_followed_by_digits_only_is_not_masked(text: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(SECRET_MASK_SWITCH, "1")
    assert mask_secrets(text) == text
