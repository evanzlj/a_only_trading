from a_only_trading.playbooks.first_fish import from_strategy


def test_first_fish_config_from_strategy():
    strategy = {
        "name": "x",
        "setup_window_bars": 48,
        "max_trade_bars": 960,
        "stop": "edge_0.30",
        "target": "mid_range",
        "flow_gate": "Q1Q2_reverse",
        "regime_gate": "high_vol",
        "role": "main_paper",
        "mode": "paper",
    }
    cfg = from_strategy(strategy, 0.0009)
    assert cfg.name == "x"
    assert cfg.setup_window_bars == 48
    assert cfg.one_way_cost == 0.0009


def test_first_fish_config_allowed_sides():
    strategy = {
        "name": "sol_short",
        "setup_window_bars": 48,
        "max_trade_bars": 960,
        "stop": "edge_0.30",
        "target": "mid_range",
        "flow_gate": "Q1Q2_reverse",
        "regime_gate": "all",
        "role": "main_paper_expansion",
        "mode": "paper",
        "allowed_sides": [-1],
    }
    cfg = from_strategy(strategy, 0.0009)
    assert cfg.allowed_sides == (-1,)
