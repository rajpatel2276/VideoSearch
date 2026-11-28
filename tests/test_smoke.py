from vidsearch.utils.config import load_config


def test_config_loads():
    cfg = load_config()
    assert cfg["device"]["fp16"] is True
