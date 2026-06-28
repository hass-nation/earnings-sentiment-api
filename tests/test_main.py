import pytest
from pydantic import ValidationError

from main import AnalyzeRequest, health


def test_analyze_request_strips_outer_whitespace():
    text = " " + ("Management discussed revenue growth. " * 3) + " "
    req = AnalyzeRequest(text=text)
    assert req.text == text.strip()


def test_analyze_request_rejects_short_text():
    with pytest.raises(ValidationError):
        AnalyzeRequest(text="too short")


def test_analyze_request_rejects_text_over_limit():
    with pytest.raises(ValidationError):
        AnalyzeRequest(text="a" * 150_001)


def test_health_payload():
    assert health() == {"status": "ok"}
