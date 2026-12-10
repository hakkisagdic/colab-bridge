"""Direct unit tests for colab_bridge.notebook: output formatting, cell naming, runtime marker handling, and the
run_steps / drive protocol with a fake tool caller."""

from colab_bridge import notebook


def test_output_text_handles_streams_display_data_errors_and_empty():
    assert notebook.output_text([]) == ""
    assert notebook.output_text(None) == ""

    # Stream text in both string and list forms, with ANSI escape codes stripped.
    assert notebook.output_text([
        {"output_type": "stream", "name": "stdout", "text": "\x1b[32mhello\x1b[0m\n"},
        {"output_type": "stream", "name": "stdout", "text": ["line 1\n", "line 2\n"]},
    ]) == "hello\nline 1\nline 2\n"

    # execute_result and display_data text/plain in string and list forms; non-plain data produces nothing.
    assert notebook.output_text([
        {"output_type": "execute_result", "data": {"text/plain": "42"}},
        {"output_type": "display_data", "data": {"text/plain": ["\n", "row 1\n", "row 2"]}},
        {"output_type": "display_data", "data": {"image/png": "AAAA"}},
    ]) == "42\nrow 1\nrow 2"

    # Error outputs format as "ename: evalue" (traceback is not included; ANSI codes are stripped).
    assert notebook.output_text([
        {
            "output_type": "error",
            "ename": "ValueError",
            "evalue": "\x1b[1;31mbad input\x1b[0m",
            "traceback": ["Traceback (most recent call last):", "ValueError: bad input"],
        },
    ]) == "ValueError: bad input"


def test_title_and_body_uses_leading_comment_or_default_with_optional_project():
    # First line starting with '#' becomes the title (trailing whitespace stripped); remaining lines are the body.
    assert notebook.title_and_body("# train model  \nprint(1)\n") == ("# train model", "print(1)\n")
    assert notebook.title_and_body("  # indented title\nx = 1", project="proj") == ("  # indented title [proj]", "x = 1")
    assert notebook.title_and_body("# title only") == ("# title only", "")

    # Code whose first line is not a comment keeps the full code as body and gets the default UNTITLED header.
    assert notebook.title_and_body("print(1)\n# later comment") == (notebook.UNTITLED, "print(1)\n# later comment")
    assert notebook.title_and_body("print(1)", project="demo") == (f"{notebook.UNTITLED} [demo]", "print(1)")


def test_split_runtime_extracts_first_valid_marker_line():
    marker = f'{notebook.RUNTIME_MARKER}{{"host": "host-1", "gpu": "Tesla T4"}}\n'
    text, runtime = notebook.split_runtime(marker + "hello\nworld\n")
    assert text == "hello\nworld\n"
    assert runtime == {"host": "host-1", "gpu": "Tesla T4"}

    # No marker line leaves output unchanged and returns None.
    assert notebook.split_runtime("plain output\n") == ("plain output\n", None)

    # Malformed JSON after the marker is kept in output and ignored.
    bad = f"{notebook.RUNTIME_MARKER}not-json\nhello\n"
    assert notebook.split_runtime(bad) == (bad, None)

    # Only the first valid marker line is consumed; any subsequent marker line is kept.
    first = f'{notebook.RUNTIME_MARKER}{{"host": "h1", "gpu": null}}\n'
    second = f'{notebook.RUNTIME_MARKER}{{"host": "h2", "gpu": "A100"}}\n'
    assert notebook.split_runtime(first + second + "done\n") == (second + "done\n", {"host": "h1", "gpu": None})


def test_cell_source_assembles_title_preamble_optional_host_guard_and_body():
    unguarded = notebook.cell_source("# train\nprint('hi')", project="proj", expected_host=None)
    assert unguarded.splitlines()[0] == "# train [proj]"
    assert repr(notebook.RUNTIME_MARKER) in unguarded
    assert notebook.MOVED not in unguarded
    assert "raise SystemExit" not in unguarded
    assert unguarded.endswith("print('hi')")
    compile(unguarded, "<cell>", "exec")

    guarded = notebook.cell_source("print('hi')", project=None, expected_host="host-a")
    assert guarded.splitlines()[0] == notebook.UNTITLED
    assert "if _colab_bridge_runtime['host'] != 'host-a':" in guarded
    assert f"raise SystemExit({notebook.MOVED!r})" in guarded
    assert guarded.endswith("print('hi')")
    compile(guarded, "<cell>", "exec")


def test_run_steps_adds_new_cell_when_title_missing_and_tracks_cell_ids():
    expected_source = notebook.cell_source("# train\nprint(1)", "demo", "host-1")
    recorded = []

    def fake_call(tool, args):
        recorded.append((tool, args))
        if tool == "get_cells":
            return {"cells": [{"id": "c1", "source": ["# other\n", "x = 1"]}]}
        if tool == "add_code_cell":
            return {"newCellId": "c2"}
        if tool == "run_code_cell":
            return {"outputs": [{"output_type": "stream", "text": "1\n"}]}
        raise AssertionError(f"unexpected tool: {tool}")

    cell_ids = []
    out = notebook.drive(notebook.run_steps("# train\nprint(1)", "demo", "host-1", cell_ids=cell_ids), fake_call)
    assert out == "1\n"
    assert cell_ids == ["c1", "c2"]
    assert recorded == [
        ("get_cells", {"cellIndexStart": 0, "cellIndexEnd": 1000, "includeOutputs": False}),
        ("add_code_cell", {"cellIndex": 1, "language": "python", "code": expected_source}),
        ("run_code_cell", {"cellId": "c2"}),
    ]

    # Without cell_ids, the same flow still works and returns the output.
    recorded.clear()
    out_no_ids = notebook.drive(notebook.run_steps("# train\nprint(1)", "demo", "host-1"), fake_call)
    assert out_no_ids == "1\n"
    assert [tool for tool, _ in recorded] == ["get_cells", "add_code_cell", "run_code_cell"]


def test_run_steps_updates_existing_cell_with_matching_title():
    expected_source = notebook.cell_source("# train\nprint(2)", "demo", None)
    recorded = []

    def fake_call(tool, args):
        recorded.append((tool, args))
        if tool == "get_cells":
            return {"cells": [
                {"id": "c1", "source": ["# other\n"]},
                {"id": "c2", "source": ["# train [demo]\n", "old code"]},
            ]}
        if tool == "update_cell":
            return {}
        if tool == "run_code_cell":
            return {"outputs": [{"output_type": "execute_result", "data": {"text/plain": "2"}}]}
        raise AssertionError(f"unexpected tool: {tool}")

    cell_ids = []
    out = notebook.drive(notebook.run_steps("# train\nprint(2)", "demo", cell_ids=cell_ids), fake_call)
    assert out == "2"
    assert cell_ids == ["c1", "c2"]
    assert recorded == [
        ("get_cells", {"cellIndexStart": 0, "cellIndexEnd": 1000, "includeOutputs": False}),
        ("update_cell", {"cellId": "c2", "content": expected_source}),
        ("run_code_cell", {"cellId": "c2"}),
    ]


def test_drive_forwards_tool_results_and_handles_non_dict_run_result():
    seen = []

    def gen():
        first = yield "step_one", {"a": 1}
        second = yield "step_two", {"prev": first}
        return f"{first}+{second}"

    def fake_call(tool, args):
        seen.append((tool, args))
        return "A" if tool == "step_one" else "B"

    assert notebook.drive(gen(), fake_call) == "A+B"
    assert seen == [("step_one", {"a": 1}), ("step_two", {"prev": "A"})]

    # When run_code_cell returns a non-dict, run_steps returns an empty string.
    def non_dict_call(tool, args):
        if tool == "get_cells":
            return {"cells": []}
        if tool == "add_code_cell":
            return {"newCellId": "c0"}
        return None

    assert notebook.drive(notebook.run_steps("print(1)"), non_dict_call) == ""
