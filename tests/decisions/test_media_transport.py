# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Native wire contracts and zero-send preflight behavior (no live inference)."""

import json
from email.parser import BytesParser
from email.policy import default

import httpx
import pytest
from pydantic import BaseModel, ConfigDict, field_serializer

from nooa import Agent, Context, DecideStrategy, is_model_visible, replayable, strategy
from nooa.decisions.context_view import DecisionContextView
from nooa.decisions.media import collect_decision_attachments
from nooa.decisions.schema import compile_decision_schema
from nooa.events import Task
from nooa.llm import Capabilities, DecisionModel, MediaSupport, ModelError
from nooa.llm.adapters.openai_decisions import OpenAIDecisionsAdapter, OpenAIDecisionsSettings
from nooa.llm.adapters.systemone_decisions import (
    SystemOneDecisionsAdapter,
    SystemOneDecisionsSettings,
)
from nooa.llm.testing import fake_llm
from nooa.media import Audio, File, Image, Media, Video

PNG = b"\x89PNG\r\n\x1a\nfixture"
JPEG = b"\xff\xd8\xfffixture"
ENDPOINT = "https://decision.example/decisions"


class RecentEvents(DecisionContextView):
    """Decision context plus the last ``n`` model-visible events."""

    def __init__(self, n: int) -> None:
        self.n = n

    async def assemble(self, agent, call):
        async for block in super().assemble(agent, call):
            yield block
        visible = [event for event in agent.event_manager.values() if is_model_visible(event)]
        for event in replayable(visible[-self.n :]):
            yield event


def decision_model(style, http, *, images=True):
    """A decision model on the ``style`` wire that sends through ``http``."""
    if style == "openai":
        support = MediaSupport(url=True)
        types = ("image/png", "image/jpeg", "image/webp", "image/gif")
        adapter = OpenAIDecisionsAdapter(
            OpenAIDecisionsSettings(model="fake", base_url=ENDPOINT.removesuffix("/decisions")),
            Capabilities(media_input=dict.fromkeys(types, support) if images else {}),
            http_client=http,
        )
    else:
        adapter = SystemOneDecisionsAdapter(
            SystemOneDecisionsSettings(
                model="fake",
                endpoint=ENDPOINT,
                image_transport="typesafe_multipart",
                typesafe_danger_zone_images=True,
            ),
            Capabilities(media_input={"image/png": MediaSupport(), "image/jpeg": MediaSupport()}),
            http_client=http,
        )
    return DecisionModel(adapter, model="fake")


@pytest.fixture(autouse=True)
def disable_auto_network_tracing(monkeypatch):
    monkeypatch.setattr("nooa.agent._auto_tracing_attempted", True)


def image_request(image=None):
    return compile_decision_schema(bool, "Visible damage?").request(
        {"photo": image or Image.from_bytes(PNG, media_type="image/png")},
    )


def response(style):
    answers = (
        [{"type": "predicate", "probability": 0.9}]
        if style == "openai"
        else {"result": {"noul": 0.9}}
    )
    return httpx.Response(200, json={"model": "fake", "answers": answers})


@pytest.mark.parametrize("style", ["openai", "systemone"])
@pytest.mark.asyncio
async def test_actual_decide_strategy_transports_native_image_and_named_dedup(style):
    seen = []

    def handler(request):
        seen.append(request)
        return response(style)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        client = decision_model(style, http)

        class Inspector(Agent, llm=fake_llm(), decision_model=client):
            @strategy(DecideStrategy(), context_view=RecentEvents(1))
            async def damaged(self, first: Image, second: Image, label: str) -> bool:
                """Visible damage?"""
                ...

        agent = Inspector()
        image = Image.from_bytes(
            PNG, media_type="image/png", **({"detail": "high"} if style == "openai" else {})
        )
        # Hidden repr=False event image slots must not be promoted. Ordinary
        # context is not decision context, even with route image permission.
        agent.event_manager.add(
            Task(prompt="earlier", images=[{"type": "image_url", "image_url": {"url": "SECRET"}}])
        )
        agent.context["hidden_photo"] = Context("SECRET ordinary context")
        assert await agent.damaged(image, second=image, label="return") is True
        assert len(seen) == 1
        request = seen[0]
        if style == "openai":
            payload = json.loads(request.content)
            assert "assets" not in payload
            message = payload["input"][0]
            assert message["role"] == "user"
            blocks = message["content"]
            assert blocks[0]["type"] == "input_text"
            state = json.loads(blocks[0]["text"])
            assert blocks[1] == {"type": "input_text", "text": "<decision-image-0>"}
            assert blocks[2] == {
                "type": "input_image",
                "image_url": image.data_url,
                "detail": "high",
            }
            assert len(blocks) == 3
            assert "TypeSafe-Danger-Zone-Images" not in request.headers
        else:
            assert request.headers["TypeSafe-Danger-Zone-Images"] == "true"
            message = BytesParser(policy=default).parsebytes(
                f"Content-Type: {request.headers['content-type']}\r\n\r\n".encode()
                + request.content
            )
            parts = list(message.iter_parts())
            assert len(parts) == 2
            assert parts[0].get_param("name", header="content-disposition") == "request"
            assert parts[0].get_content_type() == "application/json"
            assert parts[0].get_filename() is None
            payload = json.loads(parts[0].get_payload(decode=True))
            assert payload["assets"] == {"<decision-image-0>": {"type": "image", "part": "asset-0"}}
            assert parts[1].get_param("name", header="content-disposition") == "asset-0"
            assert parts[1].get_filename() == "asset-0"
            assert parts[1].get_content_type() == "image/png"
            assert parts[1].get_payload(decode=True) == PNG
            state = payload["state"]
        assert state["inputs"] == {
            "first": "<decision-image-0>",
            "second": "<decision-image-0>",
            "label": "return",
        }
        assert "SECRET" not in json.dumps(state)
        assert "hidden_photo" not in state
        assert "data:" not in json.dumps(state)


@pytest.mark.parametrize(
    "image, match",
    [
        (Image("data:image/jpeg;base64,YQ==", "image/png"), "matching MIME"),
        (Image("data:image/png;base64,!", "image/png"), "base64"),
        (Image("data:image/png;base64,", "image/png"), "nonempty"),
        (Image("data:image/png,hello", "image/png"), "base64"),
        # Only an http(s) URL may leave its type to the provider (#597).
        (Image.from_url("file:///etc/passwd"), "MIME"),
        (Image.from_url("images/chart"), "MIME"),
        (Image.from_url("file:///etc/passwd", media_type="image/png"), "URI"),
        (Image.from_url("https:///missing"), "URI"),
        (Image.from_url("https://u:p@host/image"), "URI"),
        (Image.from_url("https://host:bad/image"), "URI"),
        (Image.from_url("https://host/image#frag"), "URI"),
        (Image.from_url("https://host/image\n"), "URI"),
        (Image.from_url("https://host/" + "x" * 8192), "too long"),
        (Image.from_url("https://host/image", media_type="application/pdf"), "MIME"),
        (Image.from_url("https://host/image", detail="invalid"), "detail"),
        (Image("https://host/image", "image/png", {"url": "override"}), "metadata"),
    ],
)
def test_malformed_images_rejected_during_schema_preflight(image, match):
    with pytest.raises(ValueError, match=match):
        image_request(image)


@pytest.mark.parametrize("kind", [Audio, Video, File, Media])
def test_unsupported_native_media_and_permissions(kind):
    with pytest.raises(TypeError, match="unsupported Media"):
        compile_decision_schema(bool, "?").request(
            {"input": kind.from_bytes(b"x", media_type="application/pdf")}
        )


def test_nested_media_never_textualized_by_model_serializer():
    class Container(BaseModel):
        model_config = ConfigDict(arbitrary_types_allowed=True)
        photo: Image

        @field_serializer("photo")
        def serialize_photo(self, value):
            return value.data_url

    image = Image.from_bytes(PNG, media_type="image/png")
    for value in ([image], {"photo": image}, Container(photo=image)):
        with pytest.raises(TypeError, match="[Nn]ested"):
            compile_decision_schema(bool, "?").request({"container": value})
    with pytest.raises(TypeError, match="context block"):
        compile_decision_schema(bool, "?").request({}, context={"photo": image})
    with pytest.raises(TypeError, match="event at index"):
        compile_decision_schema(bool, "?").request({}, events=[image])


def test_bounded_images_and_dedup(monkeypatch):
    from nooa.decisions import media

    image = Image.from_bytes(PNG, media_type="image/png")
    references, attachments = collect_decision_attachments({"a": image, "b": image})
    assert references == {"a": "<decision-image-0>", "b": "<decision-image-0>"}
    assert attachments[0].input_names == ("a", "b")
    assert attachments[0].decoded_bytes() == PNG
    assert "base64" not in repr(attachments)
    _, distinct = collect_decision_attachments(
        {"a": image, "b": Image.from_bytes(PNG, media_type="image/png")}
    )
    assert len(distinct) == 2
    monkeypatch.setattr(media, "MAX_DECISION_IMAGE_BYTES", 2)
    with pytest.raises(ValueError, match="size limit"):
        image_request(image)
    monkeypatch.setattr(media, "MAX_DECISION_IMAGE_BYTES", 1024)
    monkeypatch.setattr(media, "MAX_DECISION_TOTAL_IMAGE_BYTES", len(PNG))
    with pytest.raises(ValueError, match="total size"):
        collect_decision_attachments(
            {"a": image, "b": Image.from_bytes(JPEG, media_type="image/jpeg")}
        )
    monkeypatch.setattr(media, "MAX_DECISION_IMAGES", 1)
    with pytest.raises(ValueError, match="at most"):
        media.validate_attachments(distinct)


@pytest.mark.parametrize("permissions", [(), ("image",)])
@pytest.mark.parametrize("container", [set, frozenset])
@pytest.mark.asyncio
async def test_nested_sets_reject_before_model_serializer_and_http(permissions, container):
    class Container(BaseModel):
        model_config = ConfigDict(arbitrary_types_allowed=True)
        photos: object

        @field_serializer("photos")
        def serialize_photos(self, value):
            return [image.data_url for image in value]

    sent = []
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda r: sent.append(r) or response("openai"))
    ) as http:
        client = decision_model("openai", http, images=bool(permissions))
        with pytest.raises(TypeError, match="Nested Media"):
            request = compile_decision_schema(bool, "?").request(
                {
                    "photos": Container(
                        photos=container([Image.from_bytes(PNG, media_type="image/png")])
                    )
                },
            )
            await client.adecide(request)
    assert sent == []


@pytest.mark.parametrize("permissions", [(), ("image",)])
@pytest.mark.asyncio
async def test_actual_decide_selected_event_rejects_visible_native_media_before_serializer(
    permissions, monkeypatch
):
    from nooa.events import EventBase

    monkeypatch.setattr("nooa.agent._auto_tracing_attempted", True)

    class PhotoEvent(EventBase):
        model_config = ConfigDict(arbitrary_types_allowed=True)
        photo: Image

        @field_serializer("photo")
        def serialize_photo(self, value):
            return value.data_url

    sent = []
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda r: sent.append(r) or response("openai"))
    ) as http:
        client = decision_model("openai", http, images=bool(permissions))

        class Inspector(Agent, llm=fake_llm(), decision_model=client):
            @strategy(DecideStrategy(), context_view=RecentEvents(10))
            async def check(self, text: str) -> bool:
                """Visible damage?"""
                ...

        agent = Inspector()
        agent.event_manager.add(PhotoEvent(photo=Image.from_bytes(PNG, media_type="image/png")))
        with pytest.raises(
            TypeError, match="Decision event 'PhotoEvent' field 'photo'.*Nested Media"
        ):
            await agent.check("text")
    assert sent == []


@pytest.mark.asyncio
async def test_hidden_event_native_media_not_inspected_or_sent(monkeypatch):
    from pydantic import Field

    from nooa.events import EventBase

    monkeypatch.setattr("nooa.agent._auto_tracing_attempted", True)

    class HiddenPhotoEvent(EventBase):
        model_config = ConfigDict(arbitrary_types_allowed=True)
        text: str = "visible"
        photo: Image = Field(repr=False)

    sent = []
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda r: sent.append(r) or response("openai"))
    ) as http:
        client = decision_model("openai", http, images=False)

        class Inspector(Agent, llm=fake_llm(), decision_model=client):
            @strategy(DecideStrategy(), context_view=RecentEvents(10))
            async def check(self, text: str) -> bool:
                """Visible damage?"""
                ...

        agent = Inspector()
        agent.event_manager.add(
            HiddenPhotoEvent(photo=Image.from_bytes(PNG, media_type="image/png"))
        )
        assert await agent.check("text") is True
    state = json.loads(json.loads(sent[0].content)["input"])
    assert state["events"] == [
        {"type": "HiddenPhotoEvent", "role": "user", "data": {"text": "visible"}}
    ]


@pytest.mark.parametrize(
    "value, permissions, limit, match",
    [
        (Image.from_bytes(PNG, media_type="image/png"), (), None, "can't take images"),
        (Audio.from_bytes(b"x", media_type="audio/wav"), ("image",), None, "unsupported Media"),
        ([Image.from_bytes(PNG, media_type="image/png")], ("image",), None, "nested"),
        (Image("data:image/png;base64,!", "image/png"), ("image",), None, "base64"),
        (Image.from_bytes(PNG, media_type="image/png"), ("image",), 2, "size limit"),
    ],
)
@pytest.mark.asyncio
async def test_actual_strategy_errors_preflight_without_any_http(
    value, permissions, limit, match, monkeypatch
):
    monkeypatch.setattr("nooa.agent._auto_tracing_attempted", True)
    if limit is not None:
        monkeypatch.setattr("nooa.decisions.media.MAX_DECISION_IMAGE_BYTES", limit)
    sent = []
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda r: sent.append(r) or response("openai"))
    ) as http:
        client = decision_model("openai", http, images=bool(permissions))

        class Inspector(Agent, llm=fake_llm(), decision_model=client):
            @strategy(DecideStrategy())
            async def check(self, input: object) -> bool:
                """Visible damage?"""
                ...

        with pytest.raises((TypeError, ValueError, ModelError), match=match):
            await Inspector().check(value)
    assert sent == []


@pytest.mark.parametrize("permissions", [(), ("image",)])
def test_mapping_key_media_rejected_before_model_serializer(permissions):
    class Container(BaseModel):
        model_config = ConfigDict(arbitrary_types_allowed=True)
        photos: dict[object, str]

        @field_serializer("photos")
        def serialize_photos(self, value):
            return {image.data_url: label for image, label in value.items()}

    image = Image.from_bytes(PNG, media_type="image/png")
    with pytest.raises(TypeError, match="Nested Media"):
        compile_decision_schema(bool, "?").request(
            {"container": Container(photos={image: "photo"})}
        )
