import pytest


@pytest.fixture(autouse=True)
def model_in_process(monkeypatch):
    # These tests read and steer the model object itself, so it has to run where they do.
    monkeypatch.setenv('MODEL_PROCESS', 'inline')
