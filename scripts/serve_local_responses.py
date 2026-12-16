"""Loopback-only subset of POST /v1/responses for the stock Robodive client.

The checkpoint must support the Qwen-style <tool_call> JSON template.
Only translates model I/O. No robot code or task-specific output generation.
"""

import argparse
import base64
import io
import json
import os
import re
import secrets
import select
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from uuid import uuid4

from PIL import Image

HEADER = re.compile(r'^\s*(?:<tool_call>\s*)?\{\s*"name"\s*:\s*"([^"\\]+)"\s*,\s*"arguments"\s*:\s*(?=\{)')


def messages(body):
    """Preserve user content order and the developer instruction verbatim."""
    chat = []
    for item in body["input"]:
        role = item["role"]
        if role not in ("developer", "system", "user"):
            raise ValueError("unsupported input role")
        parts = item["content"]
        if isinstance(parts, str):
            parts = [{"type": "input_text", "text": parts}]
        content = []
        for part in parts:
            if part["type"] == "input_text":
                content.append({"type": "text", "text": part["text"]})
            elif part["type"] == "input_image":
                url = part["image_url"]
                if not url.startswith(("data:image/jpeg;base64,", "data:image/png;base64,")):
                    raise ValueError("only inline JPEG or PNG data URLs are supported")
                raw = base64.b64decode(url.split(",", 1)[1], validate=True)
                with Image.open(io.BytesIO(raw), formats=("JPEG", "PNG")) as img:
                    if img.width * img.height > 4096**2:
                        raise ValueError("image too large")
                    content.append({"type": "image", "image": img.convert("RGB")})
            else:
                raise ValueError("unsupported input content")
        chat.append({"role": "system" if role == "developer" else role, "content": content})
    return chat


def tools_for_template(raw):
    tools = []
    for tool in raw:
        if tool["type"] != "function" or not tool["name"]:
            raise ValueError("expected named function tools")
        tools.append({"type": "function", "function": {k: v for k, v in tool.items() if k != "type"}})
    if not tools:
        raise ValueError("at least one tool is required")
    return tools


class ToolStream:
    """Relay the raw arguments as they arrive, excluding the outer tool envelope."""

    def __init__(self, names, emit):
        self.names = names
        self.emit = emit
        self.item = None
        self.text = ""
        self.args = ""
        self.complete = False

    def update(self, text):
        if not text.startswith(self.text):
            raise ValueError("non-monotonic model output")
        self.text = text
        if self.complete:
            return
        match = HEADER.match(text)
        if not match or match[1] not in self.names:
            return
        if self.item is None:
            self.item = {
                "type": "function_call",
                "name": match[1],
                "id": "fc_" + uuid4().hex,
                "call_id": "call_" + uuid4().hex,
            }
            self.emit(
                "response.output_item.added", item={**self.item, "arguments": "", "status": "in_progress"}
            )
        args = text[match.end() :]
        try:
            _, end = json.JSONDecoder().raw_decode(args)
        except json.JSONDecodeError:
            pass  # A subsequent token can finish this object.
        else:
            args = args[:end]
            self.complete = True
        chunk = args[len(self.args) :]
        if chunk:
            self.args = args
            self.emit("response.function_call_arguments.delta", item_id=self.item["id"], delta=chunk)

    def finish(self):
        if not self.item or not self.complete:
            return None
        text = self.text.strip()
        if text.startswith("<tool_call>"):
            if not text.endswith("</tool_call>"):
                return None
            text = text[len("<tool_call>") : -len("</tool_call>")]
        try:
            call = json.loads(text)
        except json.JSONDecodeError:
            return None
        if call != {"name": self.item["name"], "arguments": json.loads(self.args)}:
            return None
        done = {**self.item, "arguments": self.args, "status": "completed"}
        self.emit("response.function_call_arguments.done", item_id=done["id"], arguments=self.args)
        self.emit("response.output_item.done", item=done)
        return done


class Tokens:
    """Transformers streamer. Check cancellation even before the tool name arrives."""

    def __init__(self, tokenizer, stream, check):
        self.tokenizer, self.stream, self.check = tokenizer, stream, check
        self.prompt = True
        self.ids = []

    def put(self, tokens):
        self.check()
        if self.prompt:
            self.prompt = False
            return
        self.ids.extend(tokens.reshape(-1).tolist())
        text = self.tokenizer.decode(self.ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        self.stream.update(text.rstrip("\ufffd"))

    def end(self):
        pass


class LocalModel:
    def __init__(self, path):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.processor = AutoProcessor.from_pretrained(path, local_files_only=True)
        self.model = AutoModelForImageTextToText.from_pretrained(
            path, local_files_only=True, dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa"
        ).eval()
        self.lock = threading.Lock()

    def predict(self, chat, tools, limit, emit, check):
        import torch

        with self.lock, torch.inference_mode():
            check()
            batch = self.processor.apply_chat_template(
                chat,
                tools=tools,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
            ).to("cuda:0")
            parser = ToolStream({t["function"]["name"] for t in tools}, emit)
            streamer = Tokens(self.processor.tokenizer, parser, check)
            self.model.generate(**batch, max_new_tokens=limit, do_sample=False, streamer=streamer)
            return parser.finish(), int(batch.input_ids.shape[1]), len(streamer.ids)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    timeout = 90

    def reply(self, status, payload):
        raw = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        if status != 200:
            self.close_connection = True
            self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(raw)

    def check_peer(self):
        if select.select([self.connection], [], [], 0)[0] and not self.connection.recv(1, socket.MSG_PEEK):
            raise ConnectionAbortedError("client closed")

    def do_POST(self):
        if self.path != "/v1/responses":
            return self.reply(404, {"error": "unsupported path"})
        if not secrets.compare_digest(
            self.headers.get("Authorization", "").encode(), ("Bearer " + self.server.key).encode()
        ):
            return self.reply(401, {"error": "invalid local token"})
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 16 * 1024 * 1024:
                return self.reply(413, {"error": "expected a bounded request body"})
            body = json.loads(self.rfile.read(size))
            if body["model"] != self.server.model_name:
                return self.reply(400, {"error": "model does not match the served checkpoint"})
            if body.get("parallel_tool_calls") or body.get("tool_choice") not in ("required", "auto"):
                raise ValueError("expected a single tool call")
            limit = int(body["max_output_tokens"])
            if not 1 <= limit <= 8192:
                raise ValueError("invalid token limit")
            chat, tools = messages(body), tools_for_template(body["tools"])
        except (KeyError, ValueError, TypeError, OSError, AttributeError, Image.DecompressionBombError):
            return self.reply(400, {"error": "invalid Robodive request or inline image"})
        streaming = bool(body.get("stream"))
        response = {"id": "resp_" + uuid4().hex, "object": "response", "model": body["model"]}
        if streaming:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()

        def emit(kind, **fields):
            if not streaming:
                return
            event = {"type": kind, **fields}
            if kind.startswith(("response.output_item.", "response.function_call_arguments.")):
                event["output_index"] = 0
            chunk = ("data: " + json.dumps(event) + "\n\n").encode()
            self.wfile.write(f"{len(chunk):x}\r\n".encode() + chunk + b"\r\n")

        try:
            item, n_in, n_out = self.server.backend.predict(chat, tools, limit, emit, self.check_peer)
            status = "completed" if item else "incomplete"
            response.update(
                status=status,
                output=[item] if item else [],
                usage={"input_tokens": n_in, "output_tokens": n_out, "total_tokens": n_in + n_out},
            )
            if not item:
                reason = "max_output_tokens" if n_out >= limit else "invalid_tool_call"
                response["incomplete_details"] = {"reason": reason}
            if not streaming:
                return self.reply(200, response)
            emit("response." + status, response=response)
        except (ConnectionError, TimeoutError):
            self.close_connection = True
            self.log_message("client disconnected, stopped decoding")
            return
        except Exception as exc:  # noqa: BLE001 - turn backend failures into terminal API errors
            self.log_message("generation failed (%s)", type(exc).__name__)
            if not streaming:
                return self.reply(500, {"error": "local generation failed"})
            emit("error", message="local generation failed")
        self.wfile.write(b"0\r\n\r\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-dir", required=True, type=Path)
    ap.add_argument("--port", type=int, default=0)
    ap.add_argument("--ready-file", type=Path)
    args = ap.parse_args()
    key = os.getenv("LOCAL_RESPONSES_TOKEN")
    if not key or not args.model_dir.is_dir():
        ap.error("a local checkpoint directory and LOCAL_RESPONSES_TOKEN are required")
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.key = key
        server.model_name = args.model_dir.resolve().name
        server.backend = LocalModel(args.model_dir)
        url = f"http://127.0.0.1:{server.server_port}/v1/responses"
        print(f"Serving {server.model_name} at {url}", flush=True)
        if args.ready_file:
            args.ready_file.write_text(url, encoding="utf8")
        server.serve_forever()


if __name__ == "__main__":
    main()
