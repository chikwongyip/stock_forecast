"""LLM 线容错测试: 无 key 降级、JSON schema 校验、字段截断、盘后缓存陈旧判定.

全部离线, 不发起任何网络调用.
"""

import pytest

from stock_forecast.config import Settings
from stock_forecast.llm.sentiment import _validate, analyze_sentiment


def _valid_obj():
    return {
        "policy_score": 2, "industry_score": -1, "sentiment_score": 3,
        "key_positive": ["a", "b"], "key_negative": ["c"],
        "confidence": 0.8, "reasoning": "ok",
    }


def test_validate_passes_valid():
    obj = _validate(_valid_obj())
    assert obj["policy_score"] == 2
    assert obj["confidence"] == 0.8


def test_validate_missing_field_raises():
    obj = _valid_obj()
    del obj["industry_score"]
    with pytest.raises(ValueError):
        _validate(obj)


def test_validate_out_of_range_raises():
    obj = _valid_obj()
    obj["sentiment_score"] = 9
    with pytest.raises(ValueError):
        _validate(obj)


def test_validate_truncates_lists_and_clamps_confidence():
    obj = _valid_obj()
    obj["key_positive"] = ["1", "2", "3", "4", "5"]
    obj["confidence"] = 1.7
    out = _validate(obj)
    assert len(out["key_positive"]) == 3
    assert out["confidence"] == 1.0


def test_validate_float_scores_rounded():
    obj = _valid_obj()
    obj["policy_score"] = 2.4
    out = _validate(obj)
    assert out["policy_score"] == 2


def test_analyze_sentiment_no_key_degrades(monkeypatch):
    """无 DEEPSEEK_API_KEY 时不 crash, 返回 available=False."""
    monkeypatch.setenv("DEEPSEEK_API_KEY", "")
    monkeypatch.setenv("LLM_ENABLED", "")
    result = analyze_sentiment("600519")
    assert result["available"] is False
    assert result["policy_score"] == 0
    assert "LLM" in result["reasoning"] or "不可用" in result["reasoning"]


def test_llm_available_flag():
    from stock_forecast.config import llm_available

    assert llm_available(Settings(deepseek_api_key="", llm_enabled="")) is False
    assert llm_available(Settings(deepseek_api_key="sk-x", llm_enabled="")) is True
    assert llm_available(Settings(deepseek_api_key="sk-x", llm_enabled="false")) is False
    assert llm_available(Settings(deepseek_api_key="", llm_enabled="true")) is True


def test_stale_after_close(monkeypatch):
    """盘后运行复用当日缓存: 收盘(15:00)前的打分视为陈旧需刷新; 盘前照用缓存."""
    from datetime import datetime as real_dt

    from stock_forecast.llm import sentiment as sm

    class FakeDT:
        fixed = None

        @classmethod
        def now(cls):
            return cls.fixed

        @classmethod
        def fromisoformat(cls, s):
            return real_dt.fromisoformat(s)

    monkeypatch.setattr(sm, "datetime", FakeDT)
    FakeDT.fixed = real_dt(2026, 10, 29, 10, 0)
    # 收盘前: 无 scored_at 的缓存也视为新鲜(早盘打分供开盘前使用是正常场景)
    assert sm._stale_after_close({}) is False

    FakeDT.fixed = real_dt(2026, 10, 29, 22, 30)
    # 收盘后: 无 scored_at(旧缓存)或打分于收盘前 -> 陈旧
    assert sm._stale_after_close({}) is True
    assert sm._stale_after_close({"scored_at": "2026-10-29T07:49:17"}) is True
    # 收盘后打分 -> 新鲜
    assert sm._stale_after_close({"scored_at": "2026-10-29T16:00:00"}) is False
    # scored_at 非法 -> 按陈旧处理(保守刷新)
    assert sm._stale_after_close({"scored_at": "not-a-time"}) is True
