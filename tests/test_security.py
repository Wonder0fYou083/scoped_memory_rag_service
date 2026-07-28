from datetime import datetime, timedelta, timezone

import pytest

from scoped_memory.rate_limit import RateLimitExceeded, SlidingWindowRateLimiter
from scoped_memory.security import AuthenticationError, TokenService


NOW = datetime(2026, 7, 27, tzinfo=timezone.utc)


def test_token_is_bound_to_user_and_scopes():
    service = TokenService(secret="s" * 48)
    token = service.issue(user_id=105)
    context = service.verify(token)
    assert context.user_id == 105
    assert context.has_scope("memory:read")
    assert not context.has_scope("memory:delete")


def test_expired_or_wrong_audience_token_is_rejected():
    service = TokenService(secret="s" * 48)
    token = service.issue(user_id=105, now=NOW - timedelta(days=1))
    with pytest.raises(AuthenticationError):
        service.verify(token)


def test_rate_limiter_uses_sliding_window():
    limiter = SlidingWindowRateLimiter(2)
    limiter.check("user:105", now=0)
    limiter.check("user:105", now=1)
    with pytest.raises(RateLimitExceeded):
        limiter.check("user:105", now=2)
    limiter.check("user:105", now=61)
