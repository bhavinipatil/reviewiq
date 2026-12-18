def test_audit_passes_every_rule_on_demo_data(tmp_path):
    import os
    from reviewqa.app import build_agent
    from reviewqa.audit import run_audit
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ag = build_agent(None, with_llm=True, metrics_path=str(tmp_path / "m.db"))
    out = tmp_path / "audit.md"
    cwd = os.getcwd()
    os.chdir(root)
    try:
        res = run_audit(ag, str(out), n_top=6, n_random=3)
    finally:
        os.chdir(cwd)
    assert res["fails"] == {}, res["fails"]
    assert res["summary"]["answers"] > 100 and out.exists()
