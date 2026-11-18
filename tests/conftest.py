def pytest_configure(config):
    config.addinivalue_line(
        "markers", "integration: requires network access to download CIFAR-10",
    )
