"""The detection pipeline preserves frame order, bounds and error handling."""
from threading import Event
import unittest

from src.dataset.pipeline import OrderedDetectionStream


class Capture:
    def __init__(self, count):
        self.count, self.reads = count, 0

    def read(self):
        frame = self.reads
        self.reads += 1
        return (True, frame) if frame < self.count else (False, None)


class DetectionPipelineTests(unittest.TestCase):
    def test_all_frames_and_detections_arrive_in_order_without_drops(self):
        camera = Capture(30)
        received = []
        with OrderedDetectionStream(camera, lambda frame: frame*10) as stream:
            while True:
                ok, frame, prediction = stream.read()
                if not ok:
                    break
                received.append((frame, prediction))
            self.assertEqual(stream.read(), (False, None, None))
        self.assertEqual(received, [(i, i*10) for i in range(30)])
        self.assertEqual(camera.reads, 31)
        self.assertFalse(stream._worker.is_alive())

    def test_next_detection_runs_while_consumer_is_busy_with_only_one_frame_ahead(self):
        calls, ready = [], Event()
        def infer(frame):
            calls.append(frame)
            if frame == 1:
                ready.set()
            return frame
        with OrderedDetectionStream(Capture(100), infer) as stream:
            self.assertEqual(stream.read(), (True, 0, 0))
            self.assertTrue(ready.wait(2.), 'Next-frame inference did not overlap consumer work')
            self.assertEqual(calls, [0, 1])
        self.assertFalse(stream._worker.is_alive())

    def test_worker_exception_reaches_consumer_and_resources_can_close(self):
        def infer(frame):
            if frame == 2:
                raise RuntimeError('detector failed')
            return frame
        stream = OrderedDetectionStream(Capture(5), infer)
        try:
            self.assertEqual(stream.read(), (True, 0, 0))
            self.assertEqual(stream.read(), (True, 1, 1))
            with self.assertRaisesRegex(RuntimeError, 'detector failed'):
                stream.read()
        finally:
            stream.close()
        stream.close()
        self.assertFalse(stream._worker.is_alive())

    def test_empty_source_returns_end_of_stream(self):
        with OrderedDetectionStream(Capture(0), lambda _: self.fail('Inferred an empty frame')) as stream:
            self.assertEqual(stream.read(), (False, None, None))


if __name__ == '__main__':
    unittest.main()
