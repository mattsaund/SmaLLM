"""Checks the Python binding against a real model.

    SMALLM_LIB=path/to/libsmallm.so python3 test_smallm.py model.gguf

A model that sees images may have its encoders after a plus: model.gguf+mmproj.gguf.
Exits with an error when a check fails. CI runs this on every platform.
"""

import os
import sys
import tempfile
import threading

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import smallm


def check(model_path):
    """Runs every part of the binding once."""
    print("engine", smallm.version())
    model = smallm.Model(model_path)
    assert model.n_vocab > 0 and model.n_ctx_train > 0 and model.n_params > 0
    assert model.meta("general.architecture")
    assert model.meta("no.such.key") is None

    # Text survives the trip to tokens and back.
    text = "Once upon a time"
    tokens = model.tokenize(text, add_special=False)
    assert len(tokens) > 1
    assert b"".join(model.piece(token) for token in tokens).decode().strip() == text

    session = model.session(n_ctx=512, threads=2)
    assert session.n_ctx == 512

    # Low level: evaluate tokens and read the scores for the next one.
    session.eval(tokens)
    assert session.n_tokens == len(tokens)
    logits = session.logits()
    assert len(logits) == model.n_vocab
    session.clear()
    assert session.n_tokens == 0

    try:
        model.session(device=4096)
    except smallm.SmallmError as error:
        assert "GPU" in str(error)
    else:
        raise AssertionError("a session runs on a GPU that is not there")

    # High level: the same seedless greedy run gives the same text twice,
    # and the pieces handed to the callback add up to the result.
    pieces = []
    first = session.generate(text, on_text=pieces.append, max_tokens=24, temperature=0)
    assert first and "".join(pieces) == first
    assert session.stats["generated_tokens"] > 0
    assert session.generate(text, max_tokens=24, temperature=0) == first
    print("generate:", repr(first))

    # Fewer threads write the same.
    smallm.limit_threads(1)
    assert session.generate(text, max_tokens=24, temperature=0) == first
    smallm.limit_threads(0)

    # A model that has a block of its own to guess with writes the same.
    ahead = model.session(n_ctx=512, threads=2)
    print("prediction block:", ahead.use_predictor())
    assert ahead.generate(text, max_tokens=24, temperature=0) == first
    ahead.close()

    # The same as a request, whose prompt the context still has.
    reply = session.request(prompt=text, max_tokens=24, temperature=0)
    assert reply["text"] == first and not reply["reasoning"] and not reply["tool_calls"]
    # One that a grammar holds to a choice, with the pieces as they come.
    kinds = []
    reply = session.request(
        on_piece=lambda kind, piece: kinds.append(kind),
        prompt=text,
        grammar='root ::= " one" | " two"',
        max_tokens=24,
    )
    assert reply["text"] in (" one", " two") and set(kinds) == {"text"}, reply
    print("request:", repr(reply["text"]))
    try:
        session.request(prompt=text, grammar="root ::= broken")
    except smallm.SmallmError as error:
        assert "broken" in str(error)
    else:
        raise AssertionError("a broken grammar was taken")

    # Siblings answer as the session does, also at the same time.
    answers = {}

    def run(name, one):
        answers[name] = one.generate(text, max_tokens=24, temperature=0)

    others = [session.sibling() for _ in range(2)]
    threads = [threading.Thread(target=run, args=item) for item in enumerate(others)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert answers == {0: first, 1: first}, answers

    # A context goes to a file and back.
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "context")
        others[0].save(path)
        others[1].clear()
        others[1].load(path)
        assert others[1].n_tokens == others[0].n_tokens > 0
        try:
            others[1].load(os.path.join(folder, "nothing"))
        except smallm.SmallmError as error:
            assert "nothing" in str(error)
        else:
            raise AssertionError("a missing context loaded")

    # Any model makes embeddings when told how to pool its output.
    embedder = model.embedder(pooling="mean")
    vector = embedder.embed(text)
    assert abs(sum(value * value for value in vector) - 1) < 1e-3
    vectors = embedder.embed_all([text, text + " " + text, text])
    assert len(vectors) == 3 and vectors[1] != vectors[0]
    for own in (vectors[0], vectors[2]):
        assert max(abs(a - b) for a, b in zip(own, vector)) < 1e-3
    assert embedder.embed_all([]) == []
    try:
        embedder.rerank("a", "b")
    except smallm.SmallmError:
        pass
    else:
        raise AssertionError("a model without a classifier scored a document")

    # A callback that returns False stops the run.
    session.generate(text, on_text=lambda piece: False, max_tokens=24, temperature=0)
    assert session.stats["finish"] == "canceled"

    if model.has_chat_format:
        answer = session.chat([{"role": "user", "content": "Name one color."}], max_tokens=16, temperature=0)
        assert answer.strip()
        print("chat:", repr(answer))
        reply = session.request(
            messages=[{"role": "user", "content": "Name one color."}],
            response_format={
                "type": "json_schema",
                "json_schema": {"schema": {"type": "object", "properties": {"color": {"type": "string"}},
                                           "required": ["color"]}},
            },
            # A model that thinks would reach the limit before it answers.
            chat_template_kwargs={"enable_thinking": False},
            max_tokens=40,
            temperature=0,
        )
        assert reply["text"].lstrip().startswith("{"), reply
        print("request:", repr(reply["text"]))
    else:
        try:
            session.chat([{"role": "user", "content": "Hello"}])
        except smallm.SmallmError as error:
            print("chat refused as expected:", error)
        else:
            raise AssertionError("a model without a chat format answered a chat")

    # Failures arrive as exceptions with the engine's message.
    try:
        smallm.Model("/no/such/model.gguf")
    except smallm.SmallmError as error:
        assert "model.gguf" in str(error)
    else:
        raise AssertionError("a missing file loaded")

    session.close()
    model.close()


def check_images(model_path, encoders_path):
    """Shows a model images in every way the binding has."""
    model = smallm.Model(model_path)
    session = model.session(n_ctx=1024)
    assert not model.sees
    try:
        model.image(bytes(12), 2, 2)
    except smallm.SmallmError as error:
        assert "encoders" in str(error)
    else:
        raise AssertionError("a model saw without its encoders")
    try:
        model.load_encoders(encoders_path, device=4096)
    except smallm.SmallmError as error:
        assert "GPU" in str(error)
    else:
        raise AssertionError("encoders run on a GPU that is not there")
    # On a GPU where there is one, and on the CPU otherwise.
    model.load_encoders(encoders_path, device=smallm.DEVICE_AUTO)
    assert model.sees
    # Red above, blue below.
    red, blue = bytes([220, 20, 20]) * 64 * 32, bytes([20, 20, 220]) * 64 * 32
    image = model.image(red + blue, 64, 64)
    assert image.rows > 0
    for bad in (lambda: model.image(red, 64, 64), lambda: model.media(b"no image")):
        try:
            bad()
        except (ValueError, smallm.SmallmError):
            pass
        else:
            raise AssertionError("what is no image was seen")
    ask = {"messages": [{"role": "user", "content": "Name the colors."}], "max_tokens": 16, "temperature": 0}
    reply = session.request(media=[image], **ask)["text"]
    print("seen:", repr(reply))
    ask["messages"][0]["content"] = "<__media__>Name the colors."
    assert session.request(media=[image], **ask)["text"] == reply
    assert session.stats["reused_tokens"] >= image.rows
    image.close()
    session.close()
    model.close()


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("usage: python3 test_smallm.py model.gguf [more.gguf ...]")
    for path in sys.argv[1:]:
        path, _, encoders = path.partition("+")
        check(path)
        if encoders:
            check_images(path, encoders)
    print("ok")
