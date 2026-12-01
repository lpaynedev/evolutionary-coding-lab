import unittest
from unittest.mock import Mock, patch

from python_lab.local_ollama import _local, generate


class TransportTests(unittest.TestCase):
    @patch("python_lab.local_ollama.HTTPConnection")
    def test_refuses_redirect_without_following(self, http):
        connection = http.return_value
        connection.getresponse.return_value = Mock(status=302)
        with self.assertRaisesRegex(RuntimeError, "no retry"):
            _local("GET", "/api/tags")
        http.assert_called_once_with("127.0.0.1", 11434, timeout=8)
        connection.request.assert_called_once()
        connection.close.assert_called_once()

    @patch("python_lab.local_ollama.HTTPConnection")
    def test_refuses_remote_route_or_model(self, http):
        for url, model in [("https://example.org", "qwen3.8:27b"),
                           ("http://127.0.0.1:11434/api/generate", "qwen:latest")]:
            with self.assertRaises(ValueError):
                generate(url, {"model": model})
        http.assert_not_called()
