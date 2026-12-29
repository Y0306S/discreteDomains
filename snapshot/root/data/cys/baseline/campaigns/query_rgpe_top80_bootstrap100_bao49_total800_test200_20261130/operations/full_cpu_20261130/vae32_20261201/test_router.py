import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from router import Scheduler


class SchedulerTests(unittest.TestCase):
    def test_all_replicas_are_used_without_overlap(self):
        scheduler = Scheduler(32)
        active = set()
        lock = threading.Lock()
        def request(_):
            index, waiting = scheduler.acquire()
            with lock:
                self.assertNotIn(index, active)
                active.add(index)
            time.sleep(.005)
            with lock:
                active.remove(index)
            scheduler.release(index)
        with ThreadPoolExecutor(64) as pool:
            list(pool.map(request, range(256)))
        state = scheduler.snapshot()
        self.assertEqual(state['busy'], 0)
        self.assertEqual(state['queued'], 0)
        self.assertEqual(sum(state['calls']), 256)
        self.assertTrue(all(n > 0 for n in state['calls']))

    def test_sequential_ties_are_balanced(self):
        scheduler = Scheduler(32)
        for _ in range(96):
            index, _ = scheduler.acquire()
            scheduler.release(index)
        self.assertEqual(scheduler.snapshot()['calls'], [3] * 32)

    def test_queue_timeout_removes_waiter_and_recovers(self):
        scheduler = Scheduler(1)
        index, _ = scheduler.acquire()
        with self.assertRaises(TimeoutError):
            scheduler.acquire(timeout=.01)
        self.assertEqual(scheduler.snapshot()['queued'], 0)
        scheduler.release(index)
        index, _ = scheduler.acquire(timeout=.01)
        scheduler.release(index)


if __name__ == '__main__':
    unittest.main()
