from helpdesk.demo_stop import SCENARIOS, run_scenario


def test_demo_matches_the_lecture():
    """Slide Demo 1.4: chỉ ngân sách thì gọi 8 lần; có bộ phát hiện lặp thì dừng ở lần thứ 3."""
    outcomes = [run_scenario(calls, plugins) for _, calls, plugins in SCENARIOS]
    assert [(len(r.calls), r.stop.code) for r in outcomes] == [
        (8, "steps"),
        (3, "repeated_action"),
        (5, "repeated_action"),
        (3, "repeated_observation"),
        (3, "repeated_failure"),
        (3, "tokens"),
    ]
