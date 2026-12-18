from kgpu.redact import MASK, redact, register_secret


def test_registered_secret_is_removed() -> None:
    register_secret("s3cr3t-value-123")
    assert redact("token=s3cr3t-value-123 end") == f"token={MASK} end"


def test_short_values_are_not_registered() -> None:
    register_secret("abc")
    assert redact("abc") == "abc"


def test_kaggle_access_token_pattern() -> None:
    assert redact("x KGAT_0123456789abcdefABCDEF y") == f"x {MASK} y"


def test_jwt_three_parts() -> None:
    jwt = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U"
    assert redact(f"a {jwt} b") == f"a {MASK} b"


def test_dir_jwe_with_empty_second_part_in_url_path() -> None:
    # Shape of the Jupyter proxy session token seen in research (alg "dir": header..iv.ciphertext.tag).
    jwe = "eyJhbGciOiJkaXIiLCJlbmMiOiJBMTI4R0NNIn0..AbCdEfGhIjKl.c2VjcmV0LWJvZHktdGV4dA.TaGtAgTaGtAg"
    url = f"https://kkb-production.jupyter-proxy.kaggle.net/k/384700000/{jwe}/proxy/api/status"
    out = redact(url)
    assert jwe not in out
    assert out == f"https://kkb-production.jupyter-proxy.kaggle.net/k/384700000/{MASK}/proxy/api/status"


def test_bearer_header_keeps_prefix() -> None:
    assert redact("Authorization: Bearer abcdefgh12345678") == f"Authorization: Bearer {MASK}"


def test_query_token_keeps_name() -> None:
    assert redact("https://h/x?token=abcdefgh123&y=1") == f"https://h/x?token={MASK}&y=1"


def test_plain_text_untouched() -> None:
    text = "epoch 3 loss 0.1234 on 2x Tesla T4"
    assert redact(text) == text
