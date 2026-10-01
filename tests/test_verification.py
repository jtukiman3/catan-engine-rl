from catan_engine.verification import CHECKS, run_suite, suite_metadata


def test_verification_report_is_complete_and_serializable_shape():
    report = run_suite()

    assert report["ok"] is True
    assert report["summary"] == {"passed": len(CHECKS) - 1, "failed": 0, "unsupported": 1}
    assert [result["id"] for result in report["results"]] == [check.id for check in CHECKS]
    assert all(result["frames"] for result in report["results"])
    assert all({"label", "action", "scenario", "state", "layout"} <= result["frames"][0].keys() for result in report["results"])


def test_metadata_does_not_execute_or_include_playback():
    metadata = suite_metadata()

    assert [check["id"] for check in metadata["checks"]] == [check.id for check in CHECKS]
    assert all("frames" not in check for check in metadata["checks"])
