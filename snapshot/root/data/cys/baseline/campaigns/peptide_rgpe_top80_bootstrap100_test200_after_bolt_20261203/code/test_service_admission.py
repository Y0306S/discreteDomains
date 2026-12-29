"""Request failures must not permanently disable healthy shared services."""
import unittest
from dispatch import service_ready


class ServiceAdmissionTests(unittest.TestCase):
    def test_ready_math_service_keeps_historical_errors(self):
        self.assertTrue(service_ready(dict(ready=True, errors=3, calls=100)))

    def test_unready_math_service_is_rejected(self):
        self.assertFalse(service_ready(dict(ready=False, errors=0)))

    def test_vae_health_schema_is_supported(self):
        self.assertTrue(service_ready(dict(requests=10, operations={}, gpu=4, errors=1)))

    def test_unknown_health_response_is_rejected(self):
        self.assertFalse(service_ready(dict(errors=0)))


if __name__ == '__main__':
    unittest.main()
