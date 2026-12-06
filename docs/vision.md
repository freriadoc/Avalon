# Images (vision)

Qwen3.8-Flash-Next and Qwen4-35B-A3B read images, but the Avalon GGUF has no vision projector. Unsloth's
`mmproj-F16.gguf` works with Avalon as it is. Qwen3.8's is in `unsloth/Qwen3.8-Flash-Next-GGUF`. Qwen4's is in
`unsloth/Qwen4-35B-A3B-GGUF`. The installer downloads the one for the model it is installing.

The installer downloads it next to the model and checks its SHA-256 (`SKIP_VISION=1` leaves it out), and the
`avalon-server` launcher (and `scripts/avalon-server.cmd` on Windows) loads it when the file is there. By hand:

```bash
hf download unsloth/Qwen3.8-Flash-Next-GGUF mmproj-F16.gguf --local-dir Qwen3.8-Flash-Next-Avalon-GGUF
hf download unsloth/Qwen4-35B-A3B-GGUF mmproj-F16.gguf --local-dir Qwen4-35B-A3B-Avalon-GGUF
```

then add to the `llama-server` command of the [README](../README.md#run):

```
--mmproj mmproj-F16.gguf --no-mmproj-offload
```

- `--no-mmproj-offload` keeps the image encoder (0.9 GB) on the CPU, so its VRAM stays with the expert cache. An image
  then costs a few seconds of CPU before its prompt.
- At load, the server warns that Qwen-VL wants `--image-min-tokens 1024` for grounding (boxes, positions). Not needed to
  read text or describe a picture.
- Clients must be told that the model takes images. In opencode, for example, set
  `"modalities": {"input": ["text", "image"], "output": ["text"]}` on the model.

Tested on an RX 7900 XT 20 GB (gfx1100), Linux, ROCm 10.2: a test image (a red square, a blue circle, a green
triangle and the text "AVALON 42") is described exactly, text included, before a 19k-token prompt in the same request;
generation afterwards runs at 98 - 104 t/s with MTP.

Tested on an RX 6800 XT 16 GB (gfx1030), Linux, ROCm 7.14.1:
- Load time: 70 s.
- A test image (the text "AVALON 4271", a red circle, a blue square and a green triangle) is read exactly. The prompt
  is 283 tokens and takes 2.7 s, generation runs at 56 t/s, and MTP stays on.
- Daily use as an agent: an opencode session building an Unreal Engine level over MCP, which checks its work on editor
  screenshots.

Qwen4-35B-A3B with the same flags, on one RX 7900 XTX: the projector stayed in RAM, and a red field with a green
square was named.
