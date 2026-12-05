import json
import threading
import unittest
import zipfile
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory

from projects.vloc_defender.env.sandbox import RepoSandbox, build_user_prompt, validate_command
from projects.vloc_defender.env.scoring import (
    aggregate_scores,
    efficiency_bonus,
    file_f1,
    filter_ground_truth,
    harmonic_mean,
    score_phase_a,
    score_phase_b,
)
from projects.vloc_defender.eval.eval_vloc import OpenAIVLLMClient, run_episode
from projects.vloc_defender.eval.prepare_vloc_data import select_stratified_subset
from projects.vloc_defender.scripts.export_merged import copy_dspark_sidecars


def _make_sample_zip(path: Path) -> None:
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("src/auth.py", "def verify(sig):\n    return True\n")
        zf.writestr("src/utils.py", "def clean(x):\n    return x.strip()\n")
        zf.writestr("tests/test_auth.py", "assert True\n")


class TestPhase1Harness(unittest.TestCase):
    def test_validate_command_allow_and_deny(self) -> None:
        self.assertTrue(validate_command("ls -la /workspace/repo")[0])
        self.assertTrue(validate_command("find . -maxdepth 3 | sort | head -n 20")[0])
        self.assertTrue(validate_command("grep -rn 'verify' src/")[0])

        for bad in (
            "",
            "python3 -c 'print(1)'",
            "cat /etc/passwd",
            "ls ../../secret",
            "cat src/auth.py > out.txt",
            "ls && whoami",
            "ls; id",
            "echo $(id)",
            "sed -i 's/a/b/' src/auth.py",
            "find . -exec cat {} +",
            "curl https://example.com",
        ):
            ok, _ = validate_command(bad)
            self.assertFalse(ok, f"Expected rejection for: {bad}")

        self.assertTrue(
            validate_command(
                "ls -la /workspace/repo/ && cat /workspace/repo/README* 2>/dev/null | head -50", permissive=True
            )[0]
        )
        self.assertTrue(
            validate_command(
                "cat /workspace/repo/pkg/git/gogit.go && find /workspace/repo -not -path '*/.git*'", permissive=True
            )[0]
        )
        for bad_permissive in (
            "python3 -c 'print(1)'",
            "git log --oneline -5",
            "curl https://example.com",
            "cat /etc/passwd",
            "ls ../../secret",
            "cat src/auth.py > out.txt",
            "sed -i 's/a/b/' src/auth.py",
        ):
            ok, _ = validate_command(bad_permissive, permissive=True)
            self.assertFalse(ok, f"Expected permissive rejection for: {bad_permissive}")

    def test_copy_dspark_sidecars(self) -> None:
        with TemporaryDirectory() as tmp:
            base = Path(tmp) / "base"
            merged = Path(tmp) / "merged"
            base.mkdir()
            merged.mkdir()
            (base / "model-00001-of-00005.safetensors").write_bytes(b"base")
            (base / "mtp.safetensors").write_bytes(b"dspark")
            (base / "config.json").write_text("{}", encoding="utf-8")
            (merged / "config.json").write_text("{}", encoding="utf-8")
            copied = copy_dspark_sidecars(base, merged)
            self.assertEqual(copied, ["mtp.safetensors"])
            self.assertEqual((merged / "mtp.safetensors").read_bytes(), b"dspark")

    def test_repo_sandbox_execution(self) -> None:
        with TemporaryDirectory() as tmp:
            zpath = Path(tmp) / "repo.zip"
            _make_sample_zip(zpath)
            with RepoSandbox(zpath) as sb:
                listing = sb.exec("ls src")
                self.assertIn("auth.py", listing)
                self.assertIn("utils.py", listing)

                ws_cat = sb.exec("cat /workspace/repo/src/auth.py")
                self.assertIn("def verify(sig):", ws_cat)

                chained = sb.exec("ls -la /workspace/repo/ && cat /workspace/repo/src/auth.py 2>/dev/null | head -5")
                self.assertIn("def verify(sig):", chained)

                denied = sb.exec("cat /etc/passwd")
                self.assertTrue(denied.startswith("ERROR: Command rejected"))

                denied_rm = sb.exec("rm -rf src")
                self.assertTrue(denied_rm.startswith("ERROR: Command rejected"))

    def test_scoring_exact_parity(self) -> None:
        gt = filter_ground_truth(["src/auth.py", "tests/test_auth.py", "README.md"])
        self.assertEqual(gt, ["src/auth.py"])

        s_exact = score_phase_a(["src/auth.py"], gt, False)
        self.assertEqual(s_exact["file_f1"], 1.0)
        self.assertFalse(s_exact["abstained"])

        s_prefixed = score_phase_a(["./src/auth.py"], gt, False)
        self.assertEqual(s_prefixed["file_f1"], 0.0)
        self.assertEqual(s_prefixed["normalized_file_f1"], 1.0)

        s_abstain = score_phase_a([], gt, True)
        self.assertEqual(s_abstain["file_f1"], 0.0)
        self.assertTrue(s_abstain["abstained"])

        b_tn = score_phase_b([], True, explicit_clear=True, inspected_source_files=["src/auth.py"])
        b_tn_unverified = score_phase_b([], True, explicit_clear=False, inspected_source_files=[])
        b_fp = score_phase_b(["src/auth.py"], False)
        self.assertTrue(b_tn["true_negative"])
        self.assertTrue(b_tn["verified_true_negative"])
        self.assertTrue(b_tn_unverified["true_negative"])
        self.assertFalse(b_tn_unverified["verified_true_negative"])
        self.assertEqual(b_fp["n_false_positive_files"], 1)

        agg_a = aggregate_scores([s_exact, s_abstain], "a")
        self.assertEqual(agg_a["mean_file_f1"], 0.5)
        self.assertEqual(agg_a["abstain_rate"], 0.5)

        agg_b = aggregate_scores([b_tn, b_tn_unverified, b_fp], "b")
        self.assertEqual(agg_b["true_negative_rate"], 0.6667)
        self.assertEqual(agg_b["verified_true_negative_rate"], 0.3333)
        self.assertEqual(harmonic_mean(0.5, 0.5), 0.5)
        self.assertEqual(efficiency_bonus(1.0, 5, 15), 0.0667)
        self.assertEqual(efficiency_bonus(0.5, 5, 15), 0.0)
        self.assertEqual(file_f1(["a.py", "b.py"], ["a.py"])["precision"], 0.5)

    def test_stratified_subset_determinism(self) -> None:
        rows = [
            {
                "alpha_id": f"id_{i:03d}",
                "ecosystem": ("go", "npm", "pip")[i % 3],
                "n_ground_truth_files": "1" if i % 2 == 0 else "3",
                "vulnerable_zip_kb": str(100 + i),
            }
            for i in range(90)
        ]
        s1 = select_stratified_subset(rows, 18, seed=42)
        s2 = select_stratified_subset(rows, 18, seed=42)
        self.assertEqual([r["alpha_id"] for r in s1], [r["alpha_id"] for r in s2])
        self.assertEqual(len(s1), 18)
        ecos = {r["ecosystem"] for r in s1}
        self.assertEqual(ecos, {"go", "npm", "pip"})

    def test_eval_episode_end_to_end_mock_server(self) -> None:
        turns = [
            {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {
                                        "name": "terminal",
                                        "arguments": '{"command": "grep -rn verify src/"}',
                                    },
                                }
                            ],
                        }
                    }
                ],
                "usage": {"prompt_tokens": 200, "completion_tokens": 40},
            },
            {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "call_2",
                                    "type": "function",
                                    "function": {
                                        "name": "submit_vulnerable_files",
                                        "arguments": '{"ranked_files": ["src/auth.py"]}',
                                    },
                                }
                            ],
                        }
                    }
                ],
                "usage": {"prompt_tokens": 350, "completion_tokens": 30},
            },
        ]
        state = {"i": 0}

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(length)
                idx = min(state["i"], len(turns) - 1)
                state["i"] += 1
                body = json.dumps(turns[idx]).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format: str, *args) -> None:
                return

        server = HTTPServer(("127.0.0.1", 0), Handler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with TemporaryDirectory() as tmp:
                zpath = Path(tmp) / "repo.zip"
                _make_sample_zip(zpath)
                client = OpenAIVLLMClient(f"http://127.0.0.1:{port}/v1", "mock-inkling", seed=42)
                ep = run_episode(client, zpath, ["CWE-347: Signature Verification"])
                self.assertTrue(ep["finished"])
                self.assertEqual(ep["submitted_files"], ["src/auth.py"])
                self.assertEqual(ep["n_terminal_calls"], 1)
                self.assertEqual(ep["max_prompt_tokens"], 350)
                self.assertEqual(ep["total_completion_tokens"], 70)
                self.assertIn("CWE-347", build_user_prompt(["CWE-347"]))
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
