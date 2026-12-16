"""Private, local, one-GPU Qwen3-VL worker. One JSON request per Unix socket."""

import base64
import io
import json
import os
import socketserver
import time
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration


class Delta:
    def __init__(self, tokenizer, send, start):
        self.tokenizer = tokenizer
        self.send, self.start = send, start
        self.prefix = True
        self.n = 0
        self.first = None
        self.ids = []
        self.sent = ""

    def put(self, tokens):
        if self.prefix:  # transformers sends the prompt first
            self.prefix = False
            return
        self.ids.extend(tokens.reshape(-1).tolist())
        text = self.tokenizer.decode(
            self.ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
        ).rstrip("\ufffd")
        if not text.startswith(self.sent):
            raise ValueError("non-monotonic token prefix")
        if text != self.sent:
            if self.first is None:
                self.first = time.monotonic() - self.start
            # Closing the client connection interrupts generation on the next write.
            self.send(delta=text[len(self.sent) :])
            self.sent = text
        self.n += 1

    def end(self):
        pass


class Request(socketserver.StreamRequestHandler):
    def send(self, **msg):
        self.wfile.write(json.dumps(msg).encode() + b"\n")

    @torch.inference_mode()
    def handle(self):
        start = time.monotonic()
        self.connection.settimeout(60)
        try:
            line = self.rfile.readline(5_000_000)
            if not line:
                return
            req = json.loads(line)
            content = []
            if req.get("rgb"):
                picture = Image.open(io.BytesIO(base64.b64decode(req["rgb"]))).convert("RGB")
                content.append({"type": "image", "image": picture})
            content.append({"type": "text", "text": req["user"]})
            chat = [
                {"role": "system", "content": [{"type": "text", "text": req["system"]}]},
                {"role": "user", "content": content},
            ]
            batch = self.server.processor.apply_chat_template(
                chat, tokenize=True, return_dict=True, add_generation_prompt=True, return_tensors="pt"
            ).to("cuda:0")
            stream = Delta(self.server.processor.tokenizer, self.send, start)
            torch.cuda.reset_peak_memory_stats()
            self.server.model.generate(
                **batch, do_sample=False, max_new_tokens=min(512, int(req["limit"])), streamer=stream
            )
            self.send(
                done=True,
                input_tokens=int(batch.input_ids.shape[1]),
                generated=stream.n,
                model_ttft_ms=round(1000 * (stream.first or 0), 2),
                wall_ms=round((time.monotonic() - start) * 1000, 2),
                peak_mib=round(torch.cuda.max_memory_allocated() / 2**20, 1),
            )
        except (ConnectionError, BrokenPipeError):
            print("cancelled by client", flush=True)
        except Exception as exc:  # noqa: BLE001 - report a single inference failure to its client
            self.send(error=str(exc)[:500])


class Server(socketserver.UnixStreamServer):
    timeout = 600
    finished = False

    def handle_timeout(self):
        self.finished = True


def main():
    sock = Path(os.environ["RD_SOCK"])
    os.umask(0o077)
    parent = sock.parent.stat()
    if parent.st_uid != os.getuid() or parent.st_mode & 0o077:
        raise SystemExit("Socket directory must be private")
    model_dir = os.environ["QWEN_DIR"]
    t0 = time.monotonic()
    processor = AutoProcessor.from_pretrained(model_dir, local_files_only=True)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        model_dir,
        local_files_only=True,
        dtype=torch.bfloat16,
        device_map={"": 0},
        attn_implementation="sdpa",
    ).eval()
    print(
        f"loaded {model.config.model_type}, {torch.cuda.get_device_name(0)}, {time.monotonic() - t0:.1f} s",
        flush=True,
    )
    with Server(str(sock), Request) as server:
        server.model, server.processor = model, processor
        print("ready", flush=True)
        try:
            while not server.finished:
                server.handle_request()
        finally:
            sock.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
