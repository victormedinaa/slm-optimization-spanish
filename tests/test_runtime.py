import pytest
from hypothesis import given
from hypothesis import strategies as st

from slm_es.runtime import MissingReplyError, ReplayRuntime

words = st.lists(st.text(alphabet="abc123", min_size=1, max_size=5), min_size=1, max_size=30)


@given(reply_words=words, limit=st.integers(min_value=1, max_value=40))
def test_completion_never_exceeds_the_token_limit(reply_words: list[str], limit: int) -> None:
    completion = ReplayRuntime({"p": " ".join(reply_words)}).complete("p", limit)
    assert completion.tokens == min(limit, len(reply_words))
    assert completion.truncated == (len(reply_words) > limit)
    assert completion.text.split() == reply_words[:limit]


def test_unknown_prompt_raises() -> None:
    with pytest.raises(MissingReplyError):
        ReplayRuntime({"p": "r"}).complete("other", 4)
