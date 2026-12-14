"""Overlap next-frame detection with current-frame CPU tracking, in FIFO order."""

from queue import Queue, Full
from threading import Event, Semaphore, Thread


class OrderedDetectionStream:
    """Keep at most one frame ahead; never skip, reorder or reuse detections.

    Only the worker reads capture or calls infer. The consumer owns tracking
    and mutable display frames. infer must finish/copy device results before
    returning. Exceptions reach the consumer; close joins before capture release.
    """

    def __init__(self, capture, infer):
        self.capture, self.infer = capture, infer
        self._ready = Queue(maxsize=1)
        self._request = Semaphore(1)
        self._stop = Event()
        self._finished = False
        self._worker = Thread(target=self._produce, name="ordered-detection", daemon=True)
        self._worker.start()

    def _publish(self, item):
        while not self._stop.is_set():
            try:
                self._ready.put(item, timeout=.1)
                return
            except Full:
                pass

    def _produce(self):
        try:
            while not self._stop.is_set():
                self._request.acquire()
                if self._stop.is_set():
                    break
                ok, frame = self.capture.read()
                if not ok:
                    self._publish((False, None, None, None))
                    return
                result = self.infer(frame)
                self._publish((True, frame, result, None))
        except BaseException as error:
            self._publish((False, None, None, error))

    def read(self):
        if self._finished:
            return False, None, None
        ok, frame, result, error = self._ready.get()
        if error is not None:
            self._finished = True
            raise error
        if ok:
            # Release only after consumption: exactly one following frame may
            # be read/inferred while this frame goes through the CPU pipeline.
            self._request.release()
        else:
            self._finished = True
        return ok, frame, result

    def close(self):
        self._finished = True
        self._stop.set()
        self._request.release()
        self._worker.join()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
