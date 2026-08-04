from scoped_memory.retrieval.anger import RuleBasedAngerDetector


def test_neutral_gameplay_language_does_not_trigger_toxic_retrieval():
    result = RuleBasedAngerDetector().assess("这个操作应该怎么打？")
    assert result.score == 0
    assert not result.explicit_toxic_request
    assert not result.should_retrieve(threshold=0.65)


def test_multiple_anger_and_profanity_signals_cross_threshold():
    result = RuleBasedAngerDetector().assess(
        "这个傻逼菜逼队友真他妈脑残，气死我了，血压炸了，赶紧滚！！！"
    )
    assert result.score >= 0.65
    assert not result.explicit_toxic_request
    assert result.should_retrieve(threshold=0.65)


def test_explicit_profanity_request_bypasses_score_threshold():
    result = RuleBasedAngerDetector().assess("用脏话骂他，嘴臭一点")
    assert result.explicit_toxic_request
    assert result.should_retrieve(threshold=1.0)


def test_aggressive_request_variants_are_explicit():
    detector = RuleBasedAngerDetector()

    for text in ("骂死他", "往死里骂这个挂机的", "必须狠狠喷他"):
        result = detector.assess(text)
        assert result.explicit_toxic_request, text


def test_one_profanity_reaches_low_product_threshold():
    result = RuleBasedAngerDetector().assess("这个傻逼又挂机了")

    assert result.score == 0.2
    assert result.should_retrieve(threshold=0.2)


def test_reporting_that_someone_insulted_user_is_not_an_explicit_request():
    result = RuleBasedAngerDetector().assess("他刚才骂我了，我该怎么办？")
    assert not result.explicit_toxic_request
    assert not result.should_retrieve(threshold=0.65)
