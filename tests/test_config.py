from memorymesh import config


def test_attribute_registry_matches_dataset(demo_facts):
    assert config.ATTRIBUTES == demo_facts["attributes"]


def test_source_trust_matches_kind_defaults_or_is_explicit(demo_facts):
    for s in demo_facts["sources"]:
        assert 0.0 <= s["trust"] <= 1.0
        assert s["kind"] in config.TRUST_DEFAULTS


def test_thresholds_sane():
    assert 0 < config.ATTR_GRAY_RATIO < config.ATTR_SAME_RATIO <= 1
    assert 0 < config.TRUST_GAP < 1
