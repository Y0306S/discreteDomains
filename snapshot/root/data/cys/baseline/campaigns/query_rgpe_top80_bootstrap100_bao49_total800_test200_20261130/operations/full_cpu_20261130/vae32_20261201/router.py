"""One global queue dispatching unchanged requests to idle frozen VAE replicas."""
import collections
import json
import re
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class Scheduler:
    def __init__(self, size):
        self.condition = threading.Condition()
        self.busy = [False] * size
        self.calls = [0] * size
        self.cursor = 0
        self.waiters = collections.deque()
        self.queue_seconds = 0.

    def acquire(self, timeout=600):
        started = time.monotonic()
        ticket = object()
        with self.condition:
            self.waiters.append(ticket)
            try:
                while True:
                    if self.waiters[0] is ticket:
                        for offset in range(len(self.busy)):
                            index = (self.cursor + offset) % len(self.busy)
                            if not self.busy[index]:
                                self.waiters.popleft()
                                self.busy[index] = True
                                self.calls[index] += 1
                                self.cursor = (index + 1) % len(self.busy)
                                duration = time.monotonic() - started
                                self.queue_seconds += duration
                                self.condition.notify_all()
                                return index, duration
                    remaining = timeout - (time.monotonic() - started)
                    if remaining <= 0:
                        raise TimeoutError('VAE dispatcher queue timeout')
                    self.condition.wait(remaining)
            except BaseException:
                if ticket in self.waiters:
                    self.waiters.remove(ticket)
                self.condition.notify_all()
                raise

    def release(self, index):
        with self.condition:
            self.busy[index] = False
            self.condition.notify_all()

    def snapshot(self):
        with self.condition:
            return dict(workers=len(self.busy), busy=sum(self.busy), queued=len(self.waiters),
                        calls=list(self.calls), queue_seconds=self.queue_seconds)


def serve(port=23400):
    scheduler = Scheduler(32)

    class Handler(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'

        def log_message(self, *args):
            pass

        def reply(self, status, payload):
            if not isinstance(payload, bytes):
                payload = json.dumps(payload, allow_nan=False).encode()
            self.send_response(status)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self):
            if self.path == '/metrics':
                return self.reply(200, scheduler.snapshot())
            match = re.fullmatch(r'/worker/(\d+)/health', self.path)
            if not match or not 0 <= int(match[1]) < 32:
                return self.reply(404, dict(error='Unknown endpoint'))
            try:
                with urllib.request.urlopen('http://127.0.0.1:%s/health' %
                                            (23300 + int(match[1])), timeout=45) as response:
                    self.reply(200, response.read())
            except Exception as exc:
                self.reply(502, dict(error=type(exc).__name__ + ': ' + str(exc)))

        def do_POST(self):
            if not re.fullmatch(r'/worker/(?:[0-9]|[12][0-9]|3[01])/inference', self.path):
                return self.reply(404, dict(error='Unknown endpoint'))
            length = int(self.headers.get('Content-Length', '0'))
            if not 0 < length <= 16 * 2**20:
                return self.reply(413, dict(error='Invalid payload size'))
            payload = self.rfile.read(length)
            index = None
            try:
                index, waiting = scheduler.acquire()
                request = urllib.request.Request('http://127.0.0.1:%s/inference' % (23300 + index),
                    data=payload, headers={'Content-Type': 'application/json',
                                          'Authorization': self.headers.get('Authorization', '')})
                try:
                    with urllib.request.urlopen(request, timeout=600) as response:
                        status, result = response.status, json.load(response)
                except urllib.error.HTTPError as exc:
                    status, result = exc.code, json.loads(exc.read())
                result['routing'] = dict(worker=index, queue_seconds=waiting)
            except Exception as exc:
                status, result = 502, dict(error=type(exc).__name__ + ': ' + str(exc))
            finally:
                if index is not None:
                    scheduler.release(index)
            self.reply(status, result)

    class Server(ThreadingHTTPServer):
        request_queue_size = 256
        daemon_threads = True

    Server(('127.0.0.1', port), Handler).serve_forever()


if __name__ == '__main__':
    serve()
