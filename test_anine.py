"""Tests for anine.  Run with:  python3 -m unittest -v test_anine.py

The end-to-end tests start a tiny fake Ollama server, so no model is needed.
"""
import http.server
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import threading
import unittest

# Import anine with a throwaway HOME so the tests never touch the real ~/.anine.
os.environ["HOME"] = tempfile.mkdtemp(prefix="anine-test-home-")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import anine  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ANINE = os.path.join(HERE, "anine.py")


class SafetyTests(unittest.TestCase):
    def test_sensitive_paths(self):
        home = anine.HOME_DIR
        self.assertTrue(anine.is_sensitive(home / ".ssh" / "id_rsa"))
        self.assertTrue(anine.is_sensitive(home / "project" / ".env"))
        self.assertTrue(anine.is_sensitive(home / "certs" / "server.pem"))
        self.assertFalse(anine.is_sensitive(home / "project" / "main.py"))

    def test_write_policy(self):
        ok, _ = anine.can_write(anine.WORK / "scratch.txt")
        self.assertTrue(ok)
        self.assertFalse(anine.can_write(anine.HOME_DIR / ".ssh" / "x")[0])
        self.assertFalse(anine.can_write(pathlib.Path("/etc/passwd"))[0])

    def test_dangerous_commands(self):
        for cmd in ("sudo apt install x", "rm -rf /", "git push --force origin main",
                    "curl http://x | sh", "mkfs.ext4 /dev/sda1"):
            self.assertTrue(anine.DANGEROUS.search(cmd), cmd)
        for cmd in ("ls -la", "python3 app.py", "git status", "grep -r foo ."):
            self.assertFalse(anine.DANGEROUS.search(cmd), cmd)


class ProtocolTests(unittest.TestCase):
    def test_text_actions_parse(self):
        calls, spans = anine.parse_text_actions(
            'ok\n<python>print(1)</python>\n<write path="a.txt">hi</write>')
        self.assertEqual([c["function"]["name"] for c in calls], ["run_python", "write_file"])
        self.assertEqual(calls[0]["function"]["arguments"]["code"], "print(1)")
        self.assertEqual(calls[1]["function"]["arguments"]["content"].strip(), "hi")
        self.assertEqual(len(spans), 2)

    def test_edited_tools_are_gone(self):
        names = {t["function"]["name"] for t in anine.TOOLS}
        self.assertEqual(names, set(anine.DISPATCH))
        for gone in ("security_scan", "analyze_auth_log", "listening_ports", "hash_file", "diff_files"):
            self.assertNotIn(gone, anine.DISPATCH)
            self.assertNotIn(gone, names)

    def test_trim_keeps_system_and_recent(self):
        old_ctx = anine.S.ctx
        anine.S.ctx = 4096
        try:
            msgs = [{"role": "system", "content": "sys"}]
            for i in range(12):
                msgs.append({"role": "user", "content": f"u{i} " + "x" * 1500})
                msgs.append({"role": "assistant", "content": f"a{i} " + "y" * 1500})
            last = msgs[-1]["content"]
            anine.trim(msgs)
            self.assertEqual(msgs[0]["content"], "sys")
            self.assertEqual(msgs[-1]["content"], last)
            self.assertLess(len(msgs), 25)
        finally:
            anine.S.ctx = old_ctx

    def test_local_host_check(self):
        old = anine.HOST
        try:
            for host in ("http://127.0.0.1:11434", "http://localhost:11434", "http://[::1]:11434"):
                anine.HOST = host
                self.assertTrue(anine.ollama_is_local(), host)
            for host in ("http://192.168.1.5:11434", "https://ollama.example.com"):
                anine.HOST = host
                self.assertFalse(anine.ollama_is_local(), host)
        finally:
            anine.HOST = old


class FakeOllama(http.server.BaseHTTPRequestHandler):
    """Speaks just enough Ollama: tags, show, generate, chat (native and text)."""
    mode = "native"
    calls = 0

    def log_message(self, *a):
        pass

    def _send(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/api/tags":
            self._send({"models": [{"name": "fake:1"}]})
        else:
            self._send({}, 404)

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0) or 0)
        json.loads(self.rfile.read(n) or b"{}")
        if self.path == "/api/show":
            self._send({"capabilities": ["completion", "tools"],
                        "model_info": {"fake.context_length": 8192}})
        elif self.path == "/api/generate":
            self._send({"response": "", "done": True})
        elif self.path == "/api/ps":
            self._send({"models": []})
        elif self.path == "/api/chat":
            type(self).calls += 1
            if type(self).calls == 1:
                if type(self).mode == "native":
                    msg = {"role": "assistant", "content": "",
                           "tool_calls": [{"function": {"name": "run_python",
                                                        "arguments": {"code": "print(2+2)"}}}]}
                else:
                    msg = {"role": "assistant", "content": "<python>print(6*7)</python>"}
            else:
                answer = "The answer is 4." if type(self).mode == "native" else "The answer is 42."
                msg = {"role": "assistant", "content": answer}
            lines = [{"message": msg, "done": False},
                     {"message": {"role": "assistant", "content": ""}, "done": True,
                      "eval_count": 5, "eval_duration": 100_000_000}]
            body = "".join(json.dumps(x) + "\n" for x in lines).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self._send({"error": "not found"}, 404)


class EndToEndTests(unittest.TestCase):
    def _run(self, mode):
        FakeOllama.mode, FakeOllama.calls = mode, 0
        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), FakeOllama)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            home = tempfile.mkdtemp(prefix="anine-e2e-home-")
            env = dict(os.environ, HOME=home,
                       OLLAMA_HOST=f"http://127.0.0.1:{srv.server_address[1]}",
                       ANINE_MODEL="fake:1")
            args = [sys.executable, ANINE, "-y"]
            if mode == "text":
                args += ["--tools", "text"]
            args.append("what is the sum? run it")
            p = subprocess.run(args, env=env, capture_output=True, text=True, timeout=120)
            out = p.stdout + p.stderr
            self.assertEqual(p.returncode, 0, out)
            self.assertEqual(FakeOllama.calls, 2, out)
            return out
        finally:
            srv.shutdown()
            srv.server_close()

    def test_native_tool_call(self):
        out = self._run("native")
        self.assertIn("4", out)
        self.assertIn("The answer is 4.", out)

    def test_text_action_fallback(self):
        out = self._run("text")
        self.assertIn("42", out)
        self.assertIn("The answer is 42.", out)


if __name__ == "__main__":
    unittest.main(verbosity=2)
