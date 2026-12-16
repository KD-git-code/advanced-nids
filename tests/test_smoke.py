def test_package_imports() -> None:
    import harness
    import nids

    assert nids is not None
    assert harness is not None
