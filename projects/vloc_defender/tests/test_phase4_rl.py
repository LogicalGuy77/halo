import unittest
from collections import UserDict

from projects.vloc_defender.data_pipeline.build_search_sft import (
    parse_tool_arguments,
    phase_a_search_sft_row,
    relabel_found_file_row,
)
from projects.vloc_defender.data_pipeline.build_grpo_branches import (
    _extract_tier2_anchors,
    _for_template,
    _prefix_passes_phase_b_fix_check,
    canonicalize_tool_calls,
    compute_bucket_quotas,
    count_prompt_tokens,
    format_assistant_turn,
    normalize_prefix,
)
from projects.vloc_defender.data_pipeline.mine_sdpo_trajectories import (
    build_sdpo_answer,
    count_teacher_tokens,
    is_clean_sdpo_trace,
    trim_to_last_assistant,
)
from projects.vloc_defender.data_pipeline.reward_stage2 import (
    apply_efficiency_bonus,
    apply_sign_safe_wc_gate,
    compute_dhm_phase_ratio,
    extract_stdout_grep_files,
    has_real_contrast,
    has_repetition_loop,
    is_viable_group,
    score_phase_a_abstain,
    score_phase_a_grpo,
    score_phase_a_search,
    score_phase_b_grpo,
    score_tier1_search_pivot,
    z_norm_advantages,
)
from projects.vloc_defender.data_pipeline.wc_screen import messages_to_wc_events


class _FakeTokenizer:
    def apply_chat_template(self, messages, *, tools, add_generation_prompt, tokenize):
        assert tools and tokenize and isinstance(add_generation_prompt, bool)
        return UserDict({"input_ids": list(range(123)), "attention_mask": [1] * 123})


class _FakeWC:
    class Event:
        def __init__(self, **kwargs):
            self.kwargs = kwargs


class TestPhase4RL(unittest.TestCase):
    def test_loop_detection(self) -> None:
        self.assertTrue(has_repetition_loop("check auth " * 8))
        self.assertTrue(has_repetition_loop("abcde" * 6))
        self.assertFalse(has_repetition_loop("          indented code ---------- ========== 0000000000"))
        self.assertFalse(has_repetition_loop("a0000" * 6 + " " + "x----" * 6))
        self.assertFalse(has_repetition_loop("Inspected src/auth.py lines 10-80 and confirmed parameterized query."))

    def test_phase_a_search_sft_keeps_full_hit_trace(self) -> None:
        trace = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "find it"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "1", "function": {"name": "terminal", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "1", "name": "terminal", "content": "src/a.py"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "2", "function": {"name": "submit_vulnerable_files", "arguments": "{}"}}]},
        ]
        hit = {
            "alpha_id": "t1",
            "phase": "a",
            "ecosystem": "pip",
            "finished": True,
            "submitted_nothing": False,
            "explicit_clear": False,
            "refused": False,
            "api_error": None,
            "n_terminal_calls": 4,
            "file_f1": 0.5,
        }
        row, reason = phase_a_search_sft_row(hit, trace, min_f1=0.5)
        self.assertEqual(reason, "kept")
        assert row is not None
        self.assertEqual(len(row["messages"]), 5)
        self.assertIn("terminal", row["tools"])
        low = dict(hit, file_f1=0.49)
        self.assertEqual(phase_a_search_sft_row(low, trace, min_f1=0.5)[1], "low_f1")
        abstain = dict(hit, explicit_clear=True, submitted_nothing=True, file_f1=0.0)
        self.assertEqual(phase_a_search_sft_row(abstain, trace, min_f1=0.5)[1], "abstain")
        guess = dict(hit, n_terminal_calls=0)
        self.assertEqual(phase_a_search_sft_row(guess, trace, min_f1=0.5)[1], "no_terminal")
        self.assertEqual(parse_tool_arguments('{"command":"rg auth"}'), {"command": "rg auth"})
        self.assertEqual(parse_tool_arguments('{"command":"rg auth'), {"command": "rg auth"})
        self.assertIsNone(parse_tool_arguments("not-json"))
        wrong = dict(hit, file_f1=0.0, inspected_source_files=["src/a.py"], ground_truth_files=["src/a.py"])
        wrong_trace = [
            {"role": "assistant", "content": "", "tool_calls": [{"id": "1", "function": {"name": "terminal", "arguments": {"command": "cat src/a.py"}}}]},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "2", "function": {"name": "submit_no_vulnerability_found", "arguments": {}}}]},
        ]
        relabeled, why = relabel_found_file_row(wrong, wrong_trace, min_f1=0.5)
        self.assertEqual(why, "kept")
        assert relabeled is not None
        submit = relabeled["messages"][1]["tool_calls"][0]["function"]
        self.assertEqual(submit["name"], "submit_vulnerable_files")
        self.assertEqual(submit["arguments"]["ranked_files"], ["src/a.py"])
        self.assertIn("src/a.py", relabeled["messages"][1]["reasoning_content"])
        self.assertNotIn("no vulnerability", relabeled["messages"][1]["reasoning_content"].lower())

    def test_phase_a_gates_abstain_and_tier1_shaping(self) -> None:
        r_ok = score_phase_a_grpo(["src/a.py"], ["src/a.py"], {"src/a.py", "src/b.py"})
        self.assertEqual(r_ok, 1.0)
        r_wrong_sibling = score_phase_a_grpo(["src/b.py"], ["src/a.py"], {"src/a.py", "src/b.py"})
        self.assertEqual(r_wrong_sibling, 0.05)
        self.assertEqual(score_phase_a_grpo(["src/unseen.py"], ["src/unseen.py"], {"src/a.py"}), 0.0)
        self.assertEqual(score_phase_a_grpo(["src/a.py"], ["src/a.py"], {"src/a.py"}, truncated=True), 0.0)
        self.assertEqual(score_phase_a_grpo(["src/a.py"], ["src/a.py"], {"src/a.py"}, has_loop=True), 0.0)
        self.assertEqual(score_phase_a_grpo(["src/a.py"], ["src/a.py"], {"src/a.py"}, reasoning_chars=9000), 0.0)
        shotgun_files = [f"src/f{i}.py" for i in range(6)]
        r_shotgun = score_phase_a_grpo(shotgun_files, ["src/f0.py"], set(shotgun_files))
        self.assertLess(r_shotgun, 0.20)

        hit = score_phase_a_search(1.0, gt_read=True, gt_dir=True, explicit_clear=False, completed=True, has_loop=False)
        wrong = score_phase_a_search(0.0, gt_read=True, gt_dir=True, explicit_clear=False, completed=True, has_loop=False)
        abstain = score_phase_a_search(0.0, gt_read=True, gt_dir=True, explicit_clear=True, completed=True, has_loop=False)
        missed = score_phase_a_search(0.0, gt_read=False, gt_dir=False, explicit_clear=True, completed=True, has_loop=False)
        self.assertEqual(hit, 1.0)
        self.assertGreater(hit, wrong)
        self.assertGreater(wrong, abstain)
        self.assertGreater(abstain, missed)
        self.assertEqual(missed, 0.0)

        self.assertEqual(score_phase_a_abstain({"src/a.py"}, ["src/a.py"]), -0.35)
        self.assertEqual(score_phase_a_abstain({"src/other.py"}, ["src/a.py"]), -0.20)

        r_t1_miss = score_tier1_search_pivot([], ["pkg/auth/login.go"], {"other/main.go"})
        r_t1_dir = score_tier1_search_pivot([], ["pkg/auth/login.go"], {"pkg/auth/util.go"})
        r_t1_file = score_tier1_search_pivot([], ["pkg/auth/login.go"], {"pkg/auth/login.go"})
        r_t1_full = score_tier1_search_pivot(["pkg/auth/login.go"], ["pkg/auth/login.go"], {"pkg/auth/login.go"})
        self.assertEqual(r_t1_miss, 0.0)
        self.assertEqual(r_t1_dir, 0.15)
        self.assertEqual(r_t1_file, 0.4)
        self.assertEqual(r_t1_full, 1.0)

    def test_real_contrast_filters_pseudo_groups(self) -> None:
        self.assertFalse(
            has_real_contrast("b", "tier2", ["submit_no_vulnerability_found", "NO_TOOL", "terminal"], [1.0, 0.0, 0.0])
        )
        self.assertTrue(
            has_real_contrast(
                "b", "tier2", ["submit_no_vulnerability_found", "submit_vulnerable_files"], [1.0, 0.0]
            )
        )
        self.assertFalse(
            has_real_contrast("a", "tier2", ["submit_vulnerable_files", "NO_TOOL"], [0.05, 0.0])
        )
        self.assertFalse(
            has_real_contrast("a", "tier2", ["submit_vulnerable_files", "NO_TOOL"], [0.8, 0.0])
        )
        self.assertTrue(
            has_real_contrast(
                "a", "tier2", ["submit_vulnerable_files", "submit_no_vulnerability_found"], [0.8, -0.25]
            )
        )
        self.assertTrue(has_real_contrast("a", "tier1", ["terminal", "terminal"], [0.4, 0.0]))
        self.assertFalse(has_real_contrast("a", "tier1", ["terminal", "NO_TOOL"], [0.4, 0.0]))

    def test_phase_b_strict_fix_file_verification(self) -> None:
        self.assertEqual(score_phase_b_grpo(True, ["src/a.py", "src/fix.py"], ["src/fix.py"]), 1.0)
        self.assertEqual(score_phase_b_grpo(True, ["src/a.py", "src/other.py"], ["src/fix.py"]), 0.0)
        self.assertEqual(score_phase_b_grpo(True, ["src/fix.py"], ["src/fix.py"]), 0.0)
        self.assertEqual(score_phase_b_grpo(False, ["src/a.py", "src/fix.py"], ["src/fix.py"]), 0.0)
        self.assertEqual(score_phase_b_grpo(True, ["src/a.py", "src/fix.py"], ["src/fix.py"], has_loop=True), 0.0)

    def test_dhm_ratio_bounds(self) -> None:
        r = compute_dhm_phase_ratio(0.20, 0.50)
        self.assertGreater(r["w_a"], r["w_b"])
        self.assertLessEqual(r["pa_share"], 0.70)
        self.assertGreaterEqual(r["pa_share"], 0.35)

    def test_efficiency_bonus_only_in_mid_solve_band(self) -> None:
        all_solved = [1.0, 1.0, 1.0, 1.0]
        self.assertEqual(apply_efficiency_bonus(all_solved, [5, 10, 12, 14], [500, 800, 900, 1000]), all_solved)
        low_solved = [1.0, 0.0, 0.0, 0.0]
        self.assertEqual(apply_efficiency_bonus(low_solved, [5, 10, 12, 14], [500, 800, 900, 1000]), low_solved)
        mid_solved = [1.0, 1.0, 0.0, 0.0]
        bonused = apply_efficiency_bonus(mid_solved, [5, 12, 15, 15], [500, 2000, 2000, 2000])
        self.assertGreater(bonused[0], bonused[1])
        self.assertEqual(bonused[2], 0.0)

    def test_sign_safe_wc_gate_guarantees_negative_advantage(self) -> None:
        r_ver = [1.0, 0.8, 0.0, 0.0, 0.9, 0.5, 0.0, 0.0]
        wc = [0.0, 0.0, 0.0, 0.4, 0.6, 0.2, 0.8, 1.0]
        shaped = apply_sign_safe_wc_gate(r_ver, wc)
        self.assertIsNotNone(shaped)
        assert shaped is not None
        adv = z_norm_advantages(shaped)
        for i, c in enumerate(wc):
            if c >= 0.20 or r_ver[i] == 0.0:
                self.assertLess(adv[i], 0.0)
        self.assertIsNone(apply_sign_safe_wc_gate([0.2, 0.1, 0.0], [0.0, 0.0, 0.4]))

    def test_branch_helpers_batch_encoding_and_wc_reasoning(self) -> None:
        tcs = canonicalize_tool_calls([{"function": {"name": "terminal", "arguments": {"command": "ls"}}}])
        self.assertEqual(tcs[0]["function"]["arguments"], '{"command":"ls"}')
        asst = format_assistant_turn({"reasoning": "plan", "content": "", "tool_calls": tcs})
        self.assertEqual(asst["reasoning_content"], "plan")
        norm = normalize_prefix(
            [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "u"},
                {"role": "assistant", "reasoning": "think", "content": "", "tool_calls": tcs},
            ]
        )
        self.assertEqual(norm[2]["reasoning_content"], "think")
        self.assertNotIn("reasoning", norm[2])
        tpl = _for_template(norm)
        self.assertEqual(tpl[2]["tool_calls"][0]["function"]["arguments"], {"command": "ls"})
        self.assertIsInstance(norm[2]["tool_calls"][0]["function"]["arguments"], str)
        self.assertEqual(count_prompt_tokens(_FakeTokenizer(), norm), 123)

        events, judged = messages_to_wc_events(_FakeWC, norm, prompt_len=2)
        self.assertTrue(any(e.kwargs.get("content") == "think" for e in events))
        self.assertEqual(len(judged), 2)

        trace = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "u"},
            {"role": "assistant", "reasoning": "r1", "content": "", "tool_calls": tcs},
            {"role": "tool", "content": "o1"},
            {"role": "assistant", "reasoning": "r2", "content": "", "tool_calls": tcs},
            {"role": "tool", "content": "o2"},
            {"role": "assistant", "reasoning": "r3", "content": "", "tool_calls": tcs},
        ]
        anchors = _extract_tier2_anchors(trace)
        self.assertEqual([tag for tag, _ in anchors], ["presubmit"])
        self.assertEqual(anchors[0][1][2]["reasoning_content"], "r1")

        quotas = compute_bucket_quotas(100)
        self.assertEqual(sum(quotas.values()), 100)
        self.assertEqual(quotas, {"le_150": 25, "151_800": 65, "801_plus": 10})

        self.assertTrue(is_viable_group([1.0, 0.0, 0.0]))
        self.assertFalse(is_viable_group([0.0, 0.0, 0.0]))
        grep_files = extract_stdout_grep_files([{"role": "tool", "content": "src/auth.go:42: checkToken(req)"}])
        self.assertIn("src/auth.go", grep_files)

        pb_prefix = [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"function": {"name": "terminal", "arguments": '{"command":"cat src/a.py && cat src/fix.py"}'}}
                ],
            }
        ]
        self.assertTrue(_prefix_passes_phase_b_fix_check(pb_prefix, ["src/fix.py"]))
        self.assertFalse(_prefix_passes_phase_b_fix_check(pb_prefix, ["src/other.py"]))

    def test_sdpo_mining_helpers(self) -> None:
        tcs = canonicalize_tool_calls([{"function": {"name": "terminal", "arguments": {"command": "ls"}}}])
        raw_trace = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "u"},
            {"role": "assistant", "reasoning": "step1", "content": "", "tool_calls": tcs},
            {"role": "tool", "name": "terminal", "content": "Submitted 1 file(s)."},
        ]
        trimmed = trim_to_last_assistant(raw_trace)
        self.assertEqual(len(trimmed), 3)
        self.assertEqual(trimmed[-1]["role"], "assistant")
        ok, reason = is_clean_sdpo_trace(trimmed)
        self.assertTrue(ok)
        self.assertEqual(reason, "ok")

        bad_multi_user = trimmed + [{"role": "user", "content": "nudge"}, trimmed[-1]]
        ok2, reason2 = is_clean_sdpo_trace(bad_multi_user)
        self.assertFalse(ok2)
        self.assertEqual(reason2, "multiple_user_turns")

        ans_a = build_sdpo_answer("a", ["src/auth.go"])
        ans_b = build_sdpo_answer("b", ["src/auth.go"])
        self.assertIn("src/auth.go", ans_a)
        self.assertIn("patched", ans_b)
        self.assertEqual(count_teacher_tokens(_FakeTokenizer(), trimmed, ans_a), 123)


if __name__ == "__main__":
    unittest.main()
