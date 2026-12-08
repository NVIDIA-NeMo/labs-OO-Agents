# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The history rule: what the request gets when the history holds what the model can't take."""

from __future__ import annotations

from nooa.llm import (
    LLM,
    CacheBoundary,
    Capabilities,
    Input,
    Instructions,
    LLMRequest,
    LLMResponse,
    MediaCapabilities,
    MediaSupport,
    Output,
    Reasoning,
    Text,
    ToolCall,
    ToolResult,
)
from nooa.media import Audio, File, Image, Video

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 8
TEXT_ONLY = Capabilities()
VISION = Capabilities(
    tools=True,
    media=MediaCapabilities(image=MediaSupport(mime_types=("image/png",), url=True)),
)
EVERYTHING = Capabilities(
    tools=True,
    media=MediaCapabilities(
        image=MediaSupport(url=True),
        pdf=MediaSupport(url=True),
        audio=MediaSupport(url=True),
        video=MediaSupport(url=True),
    ),
)


class Recorder:
    """Adapter that answers "ok" and keeps what it was sent; its replay scope is ``me``."""

    def __init__(self, capabilities: Capabilities, replay_scope: str = "me") -> None:
        self.capabilities = capabilities
        self.replay_scope = replay_scope
        self.sent: list[LLMRequest] = []

    def _answer(self, request: LLMRequest) -> LLMResponse:
        self.sent.append(request)
        return LLMResponse(
            output=Output(parts=(Text(text="ok"),), replay_scope=self.replay_scope),
            finish_reason="stop",
            model_name="m",
        )

    async def send(self, request: LLMRequest) -> LLMResponse:
        return self._answer(request)

    def send_sync(self, request: LLMRequest) -> LLMResponse:
        return self._answer(request)


def sent(capabilities: Capabilities, request: LLMRequest, adapter: Recorder | None = None):
    adapter = adapter or Recorder(capabilities)
    LLM(adapter, model="m").call(request)
    return adapter.sent[-1]


def image() -> Image:
    return Image.from_bytes(PNG, media_type="image/png")


# ---- media ----


def test_image_on_text_only_model_becomes_a_note():
    request = LLMRequest(turns=[Input(parts=["Look:", image()])])
    turn = sent(TEXT_ONLY, request).turns[0]
    assert turn.parts == ("Look:", "[image not shown: this model can't see images]")


def test_image_jpg_is_read_as_image_jpeg():
    jpeg_only = Capabilities(
        media=MediaCapabilities(image=MediaSupport(mime_types=("image/jpeg",)))
    )
    jpg_only = Capabilities(media=MediaCapabilities(image=MediaSupport(mime_types=("image/JPG",))))
    jpg = Image.from_bytes(b"\xff\xd8\xff", media_type="image/jpg")
    jpeg = Image.from_bytes(b"\xff\xd8\xff", media_type="image/jpeg")
    request = LLMRequest(turns=[Input(parts=[jpg, jpeg])])
    assert sent(jpeg_only, request).turns[0].parts == (jpg, jpeg)
    assert sent(jpg_only, request).turns[0].parts == (jpg, jpeg)


def test_each_media_kind_has_its_note():
    pdf = File.from_bytes(b"%PDF-1.4", media_type="application/pdf")
    audio = Audio.from_bytes(b"RIFF", media_type="audio/wav")
    video = Video.from_bytes(b"\x00", media_type="video/mp4")
    text_file = File.from_bytes(b"hi", media_type="text/plain")
    request = LLMRequest(turns=[Input(parts=[pdf, audio, video, text_file])])
    assert sent(TEXT_ONLY, request).turns[0].parts == (
        "[PDF not shown: this model can't read PDFs]",
        "[audio not shown: this model can't hear audio]",
        "[video not shown: this model can't watch video]",
        "[file not shown: this model can't read this file type]",
    )
    kept = sent(EVERYTHING, request).turns[0].parts
    assert kept[:3] == (pdf, audio, video)
    assert kept[3] == "[file not shown: this model can't read this file type]"


def test_media_the_model_takes_is_kept():
    img = image()
    request = LLMRequest(turns=[Input(parts=[img])])
    assert sent(VISION, request).turns[0].parts == (img,)


def test_mime_type_not_listed_becomes_a_note():
    gif = Image.from_bytes(b"GIF89a", media_type="image/gif")
    request = LLMRequest(turns=[Input(parts=[gif])])
    assert sent(VISION, request).turns[0].parts == (
        "[image not shown: this model can't take image/gif image files]",
    )


def test_transport_the_model_lacks_becomes_a_note():
    inline_only = Capabilities(media=MediaCapabilities(image=MediaSupport(inline=True)))
    links_only = Capabilities(media=MediaCapabilities(image=MediaSupport(inline=False, url=True)))
    link = Image.from_url("https://example.com/cat.png")
    assert sent(inline_only, LLMRequest(turns=[Input(parts=[link])])).turns[0].parts == (
        "[image not shown: this model can't open image links]",
    )
    assert sent(links_only, LLMRequest(turns=[Input(parts=[image()])])).turns[0].parts == (
        "[image not shown: this model takes image files only as links]",
    )
    assert sent(links_only, LLMRequest(turns=[Input(parts=[link])])).turns[0].parts == (link,)


def test_media_inside_tool_results_becomes_a_note():
    vision_without_images = VISION.model_copy(update={"media": MediaCapabilities()})
    call = ToolCall(id="c1", name="shot", arguments="{}")
    request = LLMRequest(
        turns=[
            Input(parts=["Take a screenshot."]),
            Output(parts=(call,)),
            Input(parts=[ToolResult(tool_call_id="c1", content=["Here:", image()])]),
        ]
    )
    result = sent(vision_without_images, request).turns[2].parts[0]
    assert result == ToolResult(
        tool_call_id="c1", content=["Here:", "[image not shown: this model can't see images]"]
    )


# ---- tools ----


def tool_history() -> LLMRequest:
    return LLMRequest(
        turns=[
            Input(parts=["Weather in Paris?"]),
            Output(
                parts=(
                    Text(text="Checking."),
                    ToolCall(id="c1", name="weather", arguments='{"city": "Paris"}'),
                )
            ),
            Input(parts=[ToolResult(tool_call_id="c1", content="sunny")]),
            Output(parts=(Text(text="Sunny."),)),
            Input(parts=["Thanks"]),
        ]
    )


def test_tool_calls_and_results_become_text_on_a_model_without_tools():
    turns = sent(TEXT_ONLY, tool_history()).turns
    assert [type(t) for t in turns] == [Input, Output, Input, Output, Input]
    assert turns[1].parts == (
        Text(text="Checking."),
        Text(text='[tool call c1: weather({"city": "Paris"})]'),
    )
    assert turns[2].parts == ("[tool result of weather call c1]\nsunny",)


def test_tool_result_with_media_becomes_text_and_keeps_media_the_model_takes():
    img = image()
    text_and_images = Capabilities(media=VISION.media)
    request = LLMRequest(
        turns=[
            Output(parts=(ToolCall(id="c1", name="shot", arguments="{}"),)),
            Input(parts=[ToolResult(tool_call_id="c1", content=["Here:", img])]),
        ]
    )
    assert sent(text_and_images, request).turns[1].parts == (
        "[tool result of shot call c1]",
        "Here:",
        img,
    )


def test_tool_history_is_kept_on_a_model_with_tools():
    request = tool_history()
    assert sent(VISION, request).turns == request.turns


# ---- provider reasoning ----


def reasoning_history(scope: str | None) -> LLMRequest:
    return LLMRequest(
        turns=[
            Input(parts=["17 * 23?"]),
            Output(
                parts=(
                    Reasoning(text="multiply", native={"sig": "s1"}),
                    Text(text="391", native={"id": "msg_1"}),
                    ToolCall(id="c1", name="calc", arguments="{}", native={"id": "fc_1"}),
                ),
                replay_scope=scope,
            ),
            Input(parts=[ToolResult(tool_call_id="c1", content="391")]),
        ]
    )


def test_reasoning_of_another_scope_is_left_out_and_other_parts_keep_their_content():
    turns = sent(VISION, reasoning_history("other")).turns
    assert turns[1].parts == (
        Text(text="391"),
        ToolCall(id="c1", name="calc", arguments="{}"),
    )


def test_foreign_parallel_tool_calls_keep_arguments_and_matching_results():
    """A scope change preserves both calls and their evidence without changing history."""
    calls = tuple(
        ToolCall(
            id=f"call_{suffix}",
            name="lookup",
            arguments=f'{{"query":"café 雪 {suffix}"}}',
            native={"provider_call_id": f"native_{suffix}"},
        )
        for suffix in ("z", "a")
    )
    results = Input(
        parts=[ToolResult(tool_call_id=call.id, content=f"evidence-{call.id}") for call in calls]
    )
    request = LLMRequest(
        turns=[
            Input(parts=["Look up both items."]),
            Output(parts=calls, replay_scope="other"),
            results,
        ]
    )
    before = request.model_dump(mode="json")

    projected = sent(VISION, request)

    assert projected.turns[1].parts == tuple(
        call.model_copy(update={"native": None}) for call in calls
    )
    assert projected.turns[2] == results
    assert request.model_dump(mode="json") == before


def test_an_output_without_a_replay_scope_counts_as_another_scope():
    turns = sent(VISION, reasoning_history(None)).turns
    assert turns[1].parts == (
        Text(text="391"),
        ToolCall(id="c1", name="calc", arguments="{}"),
    )


def test_reasoning_without_provider_data_of_another_scope_is_left_out_too():
    request = LLMRequest(
        turns=[
            Input(parts=["hi"]),
            Output(parts=(Reasoning(text="thinking", native=None), Text(text="hello"))),
        ]
    )
    assert sent(VISION, request).turns[1].parts == (Text(text="hello"),)


def test_an_output_of_the_same_scope_is_sent_as_the_same_object():
    request = reasoning_history("me")
    assert sent(VISION, request).turns[1] is request.turns[1]


def test_same_scope_tool_calls_still_become_text_on_a_model_without_tools():
    request = reasoning_history("me")
    parts = sent(TEXT_ONLY, request).turns[1].parts
    assert parts == (
        Reasoning(text="multiply", native={"sig": "s1"}),
        Text(text="391", native={"id": "msg_1"}),
        Text(text="[tool call c1: calc({})]"),
    )


def test_an_output_of_only_foreign_reasoning_is_dropped_and_inputs_are_joined():
    request = LLMRequest(
        turns=[
            Input(parts=["a"]),
            Output(parts=(Reasoning(native={"sig": "x"}),), replay_scope="other"),
            Input(parts=["b"]),
            Input(parts=["c"]),
        ]
    )
    turns = sent(VISION, request).turns
    assert turns == (Input(parts=["a", "b"]), Input(parts=["c"]))


# ---- unchanged parts and the stored history ----


def test_instructions_cache_boundary_and_settings_pass_through():
    request = LLMRequest(
        turns=[Instructions(text="Be brief."), CacheBoundary(), Input(parts=["hi"])],
        tool_choice="none",
    )
    out = sent(VISION, request)
    assert out.turns == request.turns
    assert out.tool_choice == "none"
    assert out.output_type is None


def test_stored_history_is_never_changed_and_switching_back_sends_everything():
    history = (*reasoning_history("me").turns, Input(parts=["Look:", image()]))
    request = LLMRequest(turns=history)
    before = request.model_dump()
    first_turns = request.turns

    text_only = sent(TEXT_ONLY, request)
    assert text_only.turns != request.turns
    assert request.model_dump() == before
    assert request.turns is first_turns

    back = sent(EVERYTHING, request)
    assert back.turns == request.turns
    assert back is not request


def test_turns_the_rule_does_not_change_are_the_same_objects():
    request = tool_history()
    out = sent(VISION, request)
    assert isinstance(out.turns, tuple)
    assert all(a is b for a, b in zip(out.turns, request.turns, strict=True))
