import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
from deeplabel_backend import Loaded, Model, Prediction, create_app
from deeplabel_backend import weights as weights_module
from deeplabel_backend.errors import BackendError
from deeplabel_backend.host import ProcessHost
from deeplabel_backend.transfer import SECRET_HEADER
from fastapi.testclient import TestClient
from PIL import Image

SECRET = 'host-secret'


class ChildModel(Model):
    """Says which process read each image and how many it was given at once; told by its
    params to fail, run out of memory, take its time or die."""
    name = 'child'
    model_type = 'child'
    tasks = ('ocr',)
    builtin = True
    weight_roles = {'weights': 'optional'}

    def load(self, files, device):
        if 'weights' in files and files['weights'].read_bytes() == b'broken':
            raise ValueError('not a checkpoint')
        return Loaded(handle=None, facts={'pid': os.getpid()})

    def predict(self, loaded, task, images, params, contexts):
        if params.get('unpicklable'):
            return Prediction([{'text': 'x', 'confidence': 1.0, 'conf_profile': []}], {'lock': threading.Lock()})
        if params.get('exit'):
            os._exit(3)
        if params.get('fail'):
            raise ValueError('boom')
        if params.get('oom_above') and len(images) > params['oom_above']:
            raise RuntimeError('CUDA out of memory')
        time.sleep(params.get('sleep', 0))
        return [{'text': f'{os.getpid()}:{len(images)}', 'confidence': 1.0, 'conf_profile': []} for _ in images]


def images(count: int) -> list:
    return [Image.new('RGB', (12, 8), 'white') for _ in range(count)]


def read(host: ProcessHost, key: str, count: int = 1, **params) -> list[str]:
    return [r['text'] for r in host.predict(key, 'ocr', images(count), params, [None] * count).results]


def ended(pid: int) -> bool:
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        time.sleep(0.05)
    return False


@pytest.fixture
def host():
    host = ProcessHost(ChildModel())
    yield host
    host.stop()


def test_the_model_loads_and_reads_in_a_child_that_the_last_unload_ends(host):
    assert host.pid() is None
    facts = host.load('a', {}, 'cpu')
    child = host.pid()
    assert child is not None and child != os.getpid()
    assert facts == {'pid': child}
    assert read(host, 'a', 2) == [f'{child}:2', f'{child}:2']

    host.unload('a')

    assert host.pid() is None
    assert ended(child)


def test_the_child_stays_while_any_version_is_loaded_and_the_next_load_starts_another(host):
    host.load('a', {}, 'cpu')
    host.load('b', {}, 'cpu')
    child = host.pid()
    host.unload('a')
    assert host.pid() == child
    assert read(host, 'b') == [f'{child}:1']

    host.unload('b')
    assert ended(child)
    host.load('a', {}, 'cpu')
    assert host.pid() not in (None, child)


def test_the_model_s_failures_come_back_as_the_backend_errors_an_inline_model_gives(host, tmp_path):
    host.load('a', {}, 'cpu')
    child = host.pid()
    with pytest.raises(BackendError) as failed:
        read(host, 'a', fail=True)
    assert (failed.value.status, failed.value.code, failed.value.message) == (500, 'internal', 'ValueError: boom')
    # Out of memory halves the batch in the child, as it does inline, down to one image.
    assert read(host, 'a', 4, oom_above=1) == [f'{child}:1'] * 4
    with pytest.raises(BackendError) as unsent:
        read(host, 'a', unpicklable=True)
    assert (unsent.value.status, unsent.value.code) == (500, 'internal')
    assert unsent.value.message.startswith('the answer could not be sent back: ')
    with pytest.raises(BackendError) as not_loaded:
        read(host, 'b')
    assert (not_loaded.value.status, not_loaded.value.code) == (409, 'weights_not_loaded')
    assert host.pid() == child


def test_a_failed_load_leaves_no_child_behind(host, tmp_path):
    broken = tmp_path / 'broken.ckpt'
    broken.write_bytes(b'broken')
    with pytest.raises(BackendError) as failed:
        host.load('a', {'weights': broken}, 'cpu')
    assert (failed.value.status, failed.value.message) == (500, 'loading the weights failed: not a checkpoint')
    assert host.pid() is None


def test_a_child_that_dies_fails_its_call_and_forgets_its_versions(host):
    lost = []
    host.on_lost = lost.append
    host.load('a', {}, 'cpu')
    host.load('b', {}, 'cpu')
    child = host.pid()

    with pytest.raises(BackendError) as failed:
        read(host, 'a', exit=True)

    assert (failed.value.status, failed.value.message) == (500, 'the model process ended (exit code 3)')
    assert lost == [{'a', 'b'}]
    assert host.pid() is None and ended(child)
    host.load('a', {}, 'cpu')
    assert read(host, 'a') == [f'{host.pid()}:1']


def test_calls_run_side_by_side_in_the_child(host):
    host.load('a', {}, 'cpu')
    started = time.monotonic()
    with ThreadPoolExecutor(3) as pool:
        answers = list(pool.map(lambda _: read(host, 'a', sleep=0.5), range(3)))
    assert time.monotonic() - started < 1.2
    assert answers == [[f'{host.pid()}:1']] * 3


def test_a_served_backend_reads_in_its_child_and_ends_it_once_idle(tmp_path, monkeypatch):
    monkeypatch.setenv('MODEL_PROCESS', 'child')
    monkeypatch.setenv('MODEL_IDLE_UNLOAD_SECONDS', '0.2')
    monkeypatch.setattr(weights_module, 'IDLE_SWEEP_SECONDS', 0.1)
    app = create_app(ChildModel(), secret=SECRET, cache_dir=tmp_path)
    client = TestClient(app)
    host = app.state.cache.host
    try:
        body = '{"items": [{"id": "0", "image": "img"}]}'
        png = tmp_path / 'img.png'
        images(1)[0].save(png)
        response = client.post('/v1/predict/ocr', headers={SECRET_HEADER: SECRET},
                               files=[('request', ('r.json', body, 'application/json')),
                                      ('img', ('img.png', png.read_bytes(), 'image/png'))])
        assert response.status_code == 200, response.text
        child = host.pid()
        assert child not in (None, os.getpid())
        assert response.json()['results'] == [{'id': '0', 'text': f'{child}:1', 'confidence': 1.0, 'conf_profile': []}]

        assert ended(child)
        assert host.pid() is None
        assert client.get('/v1/weights/builtin', headers={SECRET_HEADER: SECRET}).json()['state'] == 'loaded'
    finally:
        host.stop()


def test_a_served_backend_forgets_what_its_dead_child_held(tmp_path, monkeypatch):
    monkeypatch.setenv('MODEL_PROCESS', 'child')
    app = create_app(ChildModel(), secret=SECRET, cache_dir=tmp_path)
    cache = app.state.cache
    try:
        with cache.use(None):
            pass
        assert cache.versions['builtin'].state == 'loaded'
        child = cache.host.pid()
        os.kill(child, 9)
        assert ended(child)
        deadline = time.monotonic() + 10
        while cache.versions['builtin'].state == 'loaded' and time.monotonic() < deadline:
            time.sleep(0.05)
        assert cache.versions['builtin'].state == 'absent'
    finally:
        cache.host.stop()


def test_an_unknown_mode_is_refused(monkeypatch, tmp_path):
    monkeypatch.setenv('MODEL_PROCESS', 'thread')
    with pytest.raises(RuntimeError, match="MODEL_PROCESS must be 'child' or 'inline', not 'thread'"):
        create_app(ChildModel(), secret=SECRET, cache_dir=tmp_path)

