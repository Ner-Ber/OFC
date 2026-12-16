"""Pytest configuration for OFC invariant / stochastic suites."""

import pytest


def pytest_configure(config):
  config.addinivalue_line(
      'markers', 'slow: stochastic / long-running Tier 2 tests'
  )


@pytest.fixture(scope='session')
def ofc_python_ok():
  """Sanity that ofc imports in this environment."""
  import ofc  # noqa: F401
  return True
