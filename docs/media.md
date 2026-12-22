# Media inputs: images, audio, video, and PDFs

Import `Image`, `Audio`, `Video`, and PDF `File` from `nooa.media` and pass them
as agent method arguments. For media created while CodeAct runs, use `show()`.

## Configure the model

A model takes media only when its entry says so, in `capabilities.media_input`.
Without it the model is text-only. [nooa connect](model-connect.md) checks
each format with a small generated file and writes the ones that pass
(agents: follow the [nooa-connect](../skills/nooa-connect/SKILL.md) skill,
which asks before any check or write). By hand:

```yaml
models:
  vision:
    adapter: openai-chat
    model: your-vision-model
    base_url: https://gateway.example/v1
    api_key_env: MODEL_KEY
    capabilities:
      media_input:
        image/png: {inline: true, url: true}
        image/jpeg: {inline: true, url: true}
        image/webp: {inline: true, url: true}
        application/pdf: {inline: true, url: false}
```

`media_input` is keyed by MIME type: an exact type such as `image/png` or
`application/pdf`, or a whole kind such as `image/*` (a lookup tries the
exact type first, then the kind). Each type says how the model takes it:

| Key | Meaning |
|---|---|
| `inline` | The content may be sent with the request (default `true`). |
| `url` | The model may be given a link instead (default `false`). |

List only what the endpoint really accepts; the adapter refuses at load a
type its API can't send. An agent that needs a kind says so when it loads
the model, and a model without it fails at once instead of at the first
request:

```python
import os
from nooa.llm import Need, load_llm

os.environ.setdefault("MODEL_KEY", "unused")
vision = load_llm("vision", require=Need.IMAGES | Need.PDFS)
```

See [model configuration](model-configuration.md) for the rest of the entry.

## Media the model produces

A reply may hold media the model made (`Image`, `Audio` or `Video` output
parts). The entry lists those types in `capabilities.media_output`, with the
same MIME keys as `media_input` (such as `media_output: ["image/*"]`), and the
adapter's own settings turn the output on: `image_generation` for
`openai-responses`, `modalities` with `audio` or `image` for `openai-chat`
and `litellm-chat` (`image` for image models behind a chat API, such as
OpenRouter's). A caller that needs it loads with `require=Need.IMAGE_OUTPUT`
(or `AUDIO_OUTPUT`, `VIDEO_OUTPUT`). Connect does not check media output;
add it to the entry by hand.

## Run an image example

The [multimodal quickstart](../examples/quickstart/13_multimodal.py) shows
CodeAct describing an image and Predict returning structured image analysis.

Configure an image-capable model with `nooa connect` and save it as
`vision`; its entry must list image types (such as `image/png`) under
`capabilities.media_input`. From a source checkout, run:

```sh
uv run python examples/quickstart/13_multimodal.py --model vision
```

This sends the bundled sample images to your provider.
For a custom configuration file, add `--config /path/to/model_config.yaml`.

## CodeAct and `show()`

Predict and default CodeAct attach media passed directly as method arguments.
In generated CodeAct code, call `show()` for media created by code or tools:

```text
show(obj: Any) -> None
```

`obj` can be an `Image`, `Audio`, `Video`, PDF `File`, PIL image, or matplotlib
figure. `show()` attaches it for the next model turn. Show individual objects;
for a list, loop over its items.

Generated code can call `show()` without an import. Hand-written helpers use
`from nooa.runtime.media_capture import show` and run inside a CodeAct cell.
Outside execution, `show()` prints a not-captured notice. If you replace or
disable CodeAct's input inspection, show the media arguments yourself.

## Media sent to a nooa-atom session

A person or a host sends a picture to an Atom session together with a message:

```python
outcome = await session.prompt("Fix what the screenshot shows.", media=[Image.from_file("bug.png")])
```

The message is admitted on `user_messages` as one item: the tuple of its text and its pictures. The turn's
input is `{"user_messages": [("Fix what the screenshot shows.", Image(...))]}`; its first cell prints that and
shows the picture, so the model reads the text with the picture. A picture sent without text is the `Image`
itself. An editor that speaks ACP sends a prompt's text and image blocks the same way. Any code that can admit
an item may send such a tuple itself: `await session.submit((text, image))`. `submit` queues the object it is given, as it does
for every item; `prompt` and `send_message` queue a copy, so use those if the sender may still change the picture.

The Atom agents show the pictures of `notification["user_messages"]` in their first cell
(`nooa_atom.agent.prefill.NotificationPrefill`); they do not search other inputs for media. A session that
hosts another agent class gets the same tuple, and that agent calls `show()` on the picture itself or sets
the same prefill on its turn method.

The message is recorded in the session with each picture's type and data and is loaded back as the same
tuple, so one that was admitted but not yet handled survives a restart. Transcripts and previews show it as
`Fix what the screenshot shows. [image image/png]`.

## Create media values

All four types support `from_file(path)`, `from_bytes(data, *, media_type)`,
and `from_url(url, *, media_type=...)`:

```python
from pathlib import Path
from nooa.media import Image, Audio, Video, File

photo = Image.from_file("photo.png")
clip = Audio.from_bytes(Path("clip.wav").read_bytes(), media_type="audio/wav")
movie = Video.from_file("clip.mp4")
report = File.from_bytes(Path("report.pdf").read_bytes(), media_type="application/pdf")
photo_ref = Image.from_url("https://example.org/photo.png", media_type="image/png")
```

`from_file` reads the whole file and guesses MIME type from its extension, with
`application/octet-stream` as the fallback. `from_bytes` requires a MIME type.
These constructors do not check the content or codecs. WAV filenames can produce
`audio/x-wav`; prefer bytes with explicit `audio/wav` for providers expecting WAV.
URL default MIME types are `image/jpeg`, `audio/wav`, `video/mp4`, and
`application/pdf`, respectively.

`from_url` stores a URL without fetching it. Image, video, and PDF URLs need
provider support and must be accessible to the provider. **Audio URLs are not
automatically downloaded** and may be rejected; prefer local WAV bytes. Fetch
remote audio in application code only with authorization and size limits.

`File` supports PDFs only, with MIME type exactly `application/pdf`. Other file
attachments are removed, even with every format enabled. Read or extract text
locally from CSV, text, or Word files and pass it as a normal argument. Use the
actual MIME type; do not label other content as PDF. Video and audio format
support, including understanding a video's audio track, varies by provider.

## Size and attachment limits

Check your provider's byte, token, resolution, page, frame, duration, and codec
limits. Resize images, sample video, split PDFs, or extract text before attaching.
Constructors have no byte-size cap. Base64 adds about one third; video adds frame
tokens. `size_bytes` is approximate (`None` for URLs). Text truncation leaves
media bytes unchanged.

Default CodeAct capture keeps the first **5 attachments per cell**, including
input inspection. Later `show()` calls print a limit notice; repeated objects
count again. Set `TruncationConfig(media_capture=MediaCaptureConfig(
max_attachments_per_execution=3))` through the agent's `truncation=` setting to
change this positive count; both classes are in `nooa.config.truncation_config`.
Limit file sizes separately. Predict's direct arguments have no per-cell cap.

## Text-only requests and replay

When a request holds media the model can't take, including attachments from
earlier turns, NOOA sends a short note in its place:

```text
[image/png not shown: this model doesn't take this media type]
```

The same happens for a link where the model takes that type inline only,
and the other way round. The notes contain no description or
transcription. Only the request changes: stored history and Python media
objects stay as they were, so the same history sent to a model that takes
the media carries the original attachments again. Reasoning written by
another model or adapter is left out of the request in the same way; see the
[replay guide](assistant-turn-replay.md).

When the endpoint says a request has too many or too large attachments
(`MediaLimit`), the runtime keeps the newest images and sends the request
again.

When the provider can't read an attachment (`MediaRejected`, such as an
expired link or a broken file), the loaded model remembers the attachments
of that request, sends it once more with a note in their place, and leaves
them out of every later request:

```text
[image/png not shown: the provider could not read it earlier]
```

If that retry fails as well, or the request had no attachments, the error
reaches the caller. The stored history keeps the attachments; another loaded
model, or a restart, sends them again.

## Connect checks

Connect checks the kinds the model's listing advertises, or the ones you
name:

```sh
uv run nooa connect your-model --as vision \
  --endpoint https://gateway.example/v1 --adapter openai-chat \
  --api-key-env MODEL_KEY --test-media-inputs image,pdf
```

Each `media:<type>` check sends one small generated file and passes when the
model describes it correctly; the types that pass are written. Test the
model on your own examples before relying on its answers. See
[what Connect checks](model-connect.md#what-connect-checks).

## Use a different model for one call

Pass a loaded model with `llm=`; its capabilities apply to that call:

```python
from nooa.llm import Need, load_llm

vision = load_llm("vision", require=Need.IMAGES)
```

then `await agent.method(image, llm=vision)` in your async application.
