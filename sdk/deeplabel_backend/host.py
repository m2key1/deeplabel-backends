import atexit
import multiprocessing
import os
import threading
from collections.abc import Callable
from concurrent.futures import Future
from itertools import count
from pathlib import Path

from . import errors, gpu, results
from .errors import BackendError
from .model import Loaded, Model, Prediction

STOP_SECONDS = 10


def predict_chunks(model: Model, loaded: Loaded, task: str, images: list, params: dict,
                   contexts: list) -> Prediction:
    """Calls predict() in batches of the model's size, halving it after running out of memory."""
    size = model.batch_size(task, params) or max(1, len(images))
    collected: list[dict] = []
    extra: dict = {}
    start = 0
    while start < len(images):
        end = start + size
        try:
            output = model.predict(loaded, task, images[start:end], params, contexts[start:end])
        except Exception as error:
            if errors.is_out_of_memory(error) and size > 1:
                size //= 2
                continue
            if errors.is_out_of_memory(error):
                raise errors.out_of_memory(str(error)) from error
            raise
        if isinstance(output, Prediction):
            extra |= output.extra
            output = output.results
        results.validate(task, output, len(images[start:end]))
        collected += output
        start = end
    return Prediction(collected, extra)


class InlineHost:
    """Runs the model in the server's own process. Every failure comes out as a BackendError,
    so a caller in another process gets the same answer."""

    def __init__(self, model: Model):
        self.model = model
        self.handles: dict[str, Loaded] = {}
        self.lock = threading.Lock()
        self.on_lost: Callable[[set[str]], None] = lambda keys: None

    def load(self, key: str, files: dict[str, Path], device: str) -> dict:
        gpu.start_measuring()
        try:
            loaded = self.model.load(files, device)
        except BackendError:
            raise
        except Exception as error:
            raise (errors.out_of_memory(str(error)) if errors.is_out_of_memory(error)
                   else errors.internal(f'loading the weights failed: {error}')) from error
        with self.lock:
            self.handles[key] = loaded
        return loaded.facts

    def predict(self, key: str, task: str, images: list, params: dict, contexts: list) -> Prediction:
        with self.lock:
            loaded = self.handles.get(key)
        if loaded is None:
            raise errors.weights_not_loaded(key)
        try:
            return predict_chunks(self.model, loaded, task, images, params, contexts)
        except BackendError:
            raise
        except results.InvalidResult as error:
            raise errors.internal(f'the model returned an invalid result: {error}') from error
        except Exception as error:
            raise errors.internal(f'{type(error).__name__}: {error}') from error

    def unload(self, key: str) -> None:
        with self.lock:
            loaded = self.handles.pop(key, None)
        if loaded is not None:
            self.model.unload(loaded)
            gpu.release()

    def peak(self) -> int | None:
        return gpu.peak()


class ProcessHost:
    """Runs the model in a child process that ends once nothing is loaded. Freeing tensors
    leaves the CUDA context and its kernels on the card, several hundred MB however little is
    loaded; only the end of the process that made them gives that back. The server itself
    never touches the card, and the next load starts a new child."""

    def __init__(self, model: Model):
        self.model = model
        self.spawn = multiprocessing.get_context('spawn')
        self.lock = threading.Lock()
        self.process = None
        self.conn = None
        self.send_lock = threading.Lock()
        self.pending: dict[int, Future] = {}
        self.ids = count()
        self.keys: set[str] = set()
        self.in_flight = 0
        self.on_lost: Callable[[set[str]], None] = lambda keys: None
        atexit.register(self.stop)

    def load(self, key: str, files: dict[str, Path], device: str) -> dict:
        # Counted before the call ends, or the child would stop as soon as it had loaded.
        with self.lock:
            self.keys.add(key)
        try:
            return self._call('load', key, files, device)
        except BaseException:
            with self.lock:
                self.keys.discard(key)
            self._stop_if_idle()
            raise

    def predict(self, key: str, task: str, images: list, params: dict, contexts: list) -> Prediction:
        return self._call('predict', key, task, images, params, contexts)

    def unload(self, key: str) -> None:
        with self.lock:
            if key not in self.keys:
                return
            self.keys.discard(key)
        self._call('unload', key)

    def peak(self) -> int | None:
        return self._call('peak', start=False)

    def pid(self) -> int | None:
        with self.lock:
            return self.process.pid if self.process is not None else None

    def _call(self, method: str, *args, start: bool = True):
        future: Future = Future()
        with self.lock:
            if self.process is None:
                if not start:
                    return None
                self._start()
            call_id = next(self.ids)
            self.pending[call_id] = future
            self.in_flight += 1
            conn = self.conn
        try:
            try:
                with self.send_lock:
                    conn.send((call_id, method, args))
            except (OSError, ValueError) as error:
                with self.lock:
                    self.pending.pop(call_id, None)
                raise errors.internal(f'the model process could not be reached: {error}') from error
            return future.result()
        finally:
            with self.lock:
                self.in_flight -= 1
            self._stop_if_idle()

    def _start(self) -> None:
        parent, child = self.spawn.Pipe()
        # Not a daemon: a model may start processes of its own, which a daemon may not.
        process = self.spawn.Process(target=serve_model, args=(self.model, child), name='model')
        process.start()
        child.close()
        self.process, self.conn, self.pending = process, parent, {}
        threading.Thread(target=self._receive, args=(process, parent, self.pending), daemon=True).start()

    def _receive(self, process, conn, pending: dict[int, Future]) -> None:
        while True:
            try:
                call_id, ok, payload = conn.recv()
            except (EOFError, OSError):
                break
            with self.lock:
                future = pending.pop(call_id, None)
            if future is None:
                continue
            if ok:
                future.set_result(payload)
            else:
                future.set_exception(BackendError(*payload))
        process.join(STOP_SECONDS)
        with self.lock:
            lost = set()
            if self.process is process:
                self.process = self.conn = None
                lost, self.keys = self.keys, set()
            unanswered = list(pending.values())
            pending.clear()
        for future in unanswered:
            future.set_exception(errors.internal(f'the model process ended (exit code {process.exitcode})'))
        if lost:
            self.on_lost(lost)

    def _stop_if_idle(self) -> None:
        with self.lock:
            if self.process is None or self.keys or self.in_flight:
                return
            conn, self.process, self.conn = self.conn, None, None
        with self.send_lock:
            try:
                conn.send(None)
            except (OSError, ValueError):
                pass

    def stop(self) -> None:
        with self.lock:
            process, conn, self.process, self.conn = self.process, self.conn, None, None
            self.keys = set()
        if process is None:
            return
        with self.send_lock:
            try:
                conn.send(None)
            except (OSError, ValueError):
                pass
        process.join(STOP_SECONDS)
        if process.is_alive():
            process.terminate()


def serve_model(model: Model, conn) -> None:
    """The child's side: every call on its own thread, as the server's threads would make them,
    until the server says stop or goes away."""
    host = InlineHost(model)
    send_lock = threading.Lock()

    def answer(call_id: int, method: str, args: tuple) -> None:
        try:
            reply = (call_id, True, getattr(host, method)(*args))
        except BackendError as error:
            reply = (call_id, False, (error.status, error.code, error.message, error.retryable))
        except Exception as error:
            reply = (call_id, False, (500, 'internal', f'{type(error).__name__}: {error}', False))
        with send_lock:
            try:
                conn.send(reply)
            except Exception as error:
                # Pickling fails before anything is written, so the call can still be answered.
                conn.send((call_id, False, (500, 'internal', f'the answer could not be sent back: {error}', False)))

    while True:
        try:
            message = conn.recv()
        except (EOFError, OSError):
            break
        if message is None:
            break
        threading.Thread(target=answer, args=message, daemon=True).start()


def make_host(model: Model, mode: str | None = None) -> InlineHost | ProcessHost:
    mode = mode or os.environ.get('MODEL_PROCESS', 'child')
    if mode == 'child':
        return ProcessHost(model)
    if mode == 'inline':
        return InlineHost(model)
    raise RuntimeError(f"MODEL_PROCESS must be 'child' or 'inline', not {mode!r}")
