"""Offline tests with synthetic responses and no browser profiles."""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import click
import httpx
from click.testing import CliRunner

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
import google_media_dl as media  # noqa: E402

STREAM = {"url": "https://media.googlevideo.com/videoplayback?itag=18", "clen": 8}


class DownloadTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.output = Path(folder.name) / "movie"
        self.output.write_bytes(b"previous")

    def download(self, handler, stream=STREAM):
        client = httpx.Client
        with patch.object(
            media.httpx,
            "Client",
            side_effect=lambda **kw: client(
                transport=httpx.MockTransport(handler), **kw
            ),
        ):
            media.download_stream(stream, self.output)

    def test_browser_credentials_do_not_leave_the_browser(self):
        cookies = httpx.Cookies()
        cookies.set("account", "dummy", domain=".google.com", path="/")
        cookies.set("media", "dummy", domain=".googlevideo.com", path="/")
        cookies.set("private", "dummy", domain="media.googlevideo.com", path="/private")
        request = httpx.Request("GET", STREAM["url"], cookies=cookies)
        self.assertEqual(request.headers["cookie"], "media=dummy")
        media.check_media_request(request)
        self.assertNotIn("cookie", request.headers)

    def test_only_google_domains_are_imported_into_the_browser(self):
        def fake_cookie(domain, expired=False):
            cookie = Mock(
                domain=domain, path="/private", secure=True, expires=None, value="dummy"
            )
            cookie.name = "account"
            cookie.is_expired.return_value = expired
            return cookie

        source = Mock()
        source.extract_cookies_from_browser.return_value = [
            fake_cookie(".google.com"),
            fake_cookie(".notgoogle.com"),
            fake_cookie("google.com.invalid"),
            fake_cookie("drive.google.com", expired=True),
        ]
        with patch.dict(sys.modules, {"yt_dlp.cookies": source}):
            browser = media.extract_cookies("mock")
        self.assertEqual(len(browser), 1)
        self.assertEqual(browser[0]["domain"], ".google.com")
        self.assertEqual(browser[0]["path"], "/private")
        self.assertTrue(browser[0]["secure"])
        self.assertFalse(
            media.is_google_drive_url("https://drive.google.com.invalid/file/d/id")
        )

    def test_failed_mux_keeps_existing_output(self):
        streams = [
            {**STREAM, "itag": 18, "height": 360, "mime": "video/mp4", "res": "360p"},
            {**STREAM, "itag": 140, "height": 0, "mime": "audio/mp4", "res": "audio"},
        ]

        def mux(cmd, **kwargs):
            Path(cmd[-1]).write_bytes(b"partial")
            return Mock(returncode=1, stderr="interrupted")

        with (
            patch.object(media, "try_ytdlp", return_value=(False, "")),
            patch.object(media, "extract_cookies", return_value=[]),
            patch.object(media, "capture_streams", return_value=(streams, "test")),
            patch.object(media, "download_stream"),
            patch.object(media.subprocess, "run", side_effect=mux),
        ):
            result = CliRunner().invoke(
                media.cli,
                ["-b", "mock", "https://drive.google.com/file/d/id", str(self.output)],
            )
        self.assertIn("muxing failed", result.output)
        self.assertEqual(self.output.read_bytes(), b"previous")

    def test_invalid_initial_origin_is_blocked_before_transport(self):
        def unexpected(request):
            self.fail("media origin contacted")

        with self.assertRaises(click.ClickException):
            self.download(
                unexpected, {"url": "http://media.googlevideo.com/file?itag=18"}
            )
        self.assertEqual(self.output.read_bytes(), b"previous")

    def test_no_cookie_replay_after_redirect_or_short_range(self):
        requests = []

        def respond(request):
            requests.append(request)
            self.assertNotIn("cookie", request.headers)
            if len(requests) == 1:
                return httpx.Response(
                    302,
                    headers={
                        "Location": "https://cdn.googlevideo.com/next",
                        "Set-Cookie": "dummy=placeholder; Domain=.googlevideo.com; Secure; Path=/",
                    },
                )
            if len(requests) == 2:
                return httpx.Response(
                    206, headers={"Content-Range": "bytes 0-2/8"}, content=b"abc"
                )
            self.assertEqual(request.headers["range"], "bytes=3-7")
            return httpx.Response(
                206, headers={"Content-Range": "bytes 3-7/8"}, content=b"defgh"
            )

        self.download(respond)
        self.assertEqual(self.output.read_bytes(), b"abcdefgh")
        self.assertEqual(len(requests), 3)

    def test_bad_destination_never_contacted(self):
        for url in [
            "http://media.googlevideo.com/file",
            "https://googlevideo.com.invalid/file",
            "https://notgooglevideo.com/file",
            "https://drive.google.com:8443/file",
            "https://example.org/file",
        ]:
            seen = []

            def redirect(request):
                seen.append(request.url)
                return httpx.Response(302, headers={"Location": url})

            with self.assertRaises(click.ClickException):
                self.download(redirect)
            self.assertEqual(len(seen), 1)
            self.assertEqual(self.output.read_bytes(), b"previous")

    def test_invalid_or_incomplete_response_preserves_destination(self):
        for response in [
            httpx.Response(200, content=b"short"),
            httpx.Response(
                206, headers={"Content-Range": "bytes 2-4/8"}, content=b"gap"
            ),
            httpx.Response(
                206, headers={"Content-Range": "bytes 0-2/9"}, content=b"abc"
            ),
            httpx.Response(
                206, headers={"Content-Range": "bytes 0-2/8"}, content=b"abc"
            ),
            httpx.Response(206, content=b""),
        ]:
            with self.assertRaises(click.ClickException):
                self.download(lambda _: response)
            self.assertEqual(self.output.read_bytes(), b"previous")
            self.assertEqual(list(self.output.parent.iterdir()), [self.output])


if __name__ == "__main__":
    unittest.main()
