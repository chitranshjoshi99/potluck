# Potluck

Pool the computers on your Wi-Fi to run AI models. Each device brings what it has, and every job goes to the one that will finish it soonest.

One program, no dependencies, for macOS (Apple silicon), Windows and Linux.

## Start

Early version: tested so far only with several copies on one Mac. The Windows and Linux builds compile but have not been run yet.

1. On each device, download the file for its system from this repository's **Releases** page:

   | Device | File |
   | --- | --- |
   | Mac with Apple silicon | `potluck-darwin-arm64` |
   | Windows PC | `potluck-windows-amd64.exe` |
   | Windows on ARM | `potluck-windows-arm64.exe` |
   | Linux PC | `potluck-linux-amd64` |
   | Linux on ARM | `potluck-linux-arm64` |

   Or build them all with `./build.sh` (needs [Go](https://go.dev) 1.26 or newer).
2. Run it. A page opens at `http://localhost:47880`.
   - **Mac:** in Terminal, run `chmod +x ~/Downloads/potluck-darwin-arm64`, then `~/Downloads/potluck-darwin-arm64`. The app is unsigned, so macOS may block it: choose **System Settings > Privacy & Security > Open Anyway**, then run it again.
   - **Windows:** double-click it. If SmartScreen appears, choose **More info > Run anyway**. Allow it on private networks when the firewall asks.
   - **Linux:** `chmod +x` the file, then run it.
3. Click **Install the AI engine** on each device. This downloads a pinned, checksum-verified [llama.cpp](https://github.com/ggml-org/llama.cpp) build.
4. On the second device, choose **Add a device** and enter the first one's join code.
5. Put a `.gguf` model in `~/.potluck/models` on any device. Use **Copy here** on the page to send it to others.

If devices don't find each other, the router probably blocks discovery (common on guest networks). Use **Add a device** and type an address. If that fails too, allow Potluck through the device's firewall: TCP 47801 and UDP 47800.

## Use it from other apps

Any OpenAI-compatible client on the same computer can use `http://localhost:47880/v1` (chat, completions, embeddings, models). Use `"model": "auto"` for the largest model that fits on one device.

| Header | Effect |
| --- | --- |
| `X-Potluck-Device: <id>` | Run on this device only (IDs are in `/api/state`) |
| `X-Potluck-Split: force` | Share the model across devices even if one could hold it |

## How work is assigned

Each device estimates how long a job would take on every other device:

    time = loading (if needed) + (words to read / reading speed + words to write / writing speed) x queue

- **Writing speed** depends on memory bandwidth, **reading speed** on raw compute. That is why a Mac with fast memory can win at chat while a gaming PC wins at long documents.
- Speeds start as estimates from the processor type and are replaced by measurements from real jobs. **Measure speeds** does this on demand.
- **Many jobs at once** spread out, because a queue makes a device slower.
- **Large embedding batches** are cut into chunks that all devices work through together.
- **Models too big for any one device** are split by layers across several. This makes them possible, not fast: every word crosses the network. Use a cable if you can.

## Options

| Flag | Default | |
| --- | --- | --- |
| `-mem` | GPU memory, or 60% of RAM | GB to offer |
| `-ctx` | 8192 | Longest conversation, in tokens |
| `-idle` | 5m | Unload models unused for this long |
| `-name` | Host name | Name shown to others |
| `-engine` | | Folder with your own `llama-server`, for example a CUDA build |
| `-dir`, `-port`, `-ui`, `-open` | | Data folder, ports, open browser |

`-mem` limits what Potluck plans for. When a model is split, llama.cpp divides it by each device's total memory, so the share a device receives can exceed its `-mem`.

## Security

- Devices talk over mutual TLS 1.3 with a key derived from the join code. Without the code, a device can't connect or read traffic.
- **Everyone with the code is fully trusted.** They can run jobs, read your models, and use your memory. A device that runs a prompt can see that prompt.
- llama.cpp's sharing server has no security of its own, so it only listens locally and is reached through the encrypted connection.
- The page and API answer only to the same computer, and refuse requests from other websites.
- To remove a device, use **Make a new code** on one of the others and enter it on the rest.

## Limits

- Phones and tablets can't contribute.
- NPUs are not used; llama.cpp's standard builds run on CPUs and GPUs.
- Text models only: no images or audio.
- Models published in several `.gguf` parts must be merged first (`llama-gguf-split --merge`).
- Sharing needs the same engine build on every device.
- If Potluck is force-quit, its engine processes can be left running.

## Code

| File | |
| --- | --- |
| `mesh.go` | Discovery, join codes, encryption |
| `hardware.go` | Processor detection and speed estimates |
| `models.go` | Reading model files |
| `scheduler.go` | Choosing devices (pure functions) |
| `engine.go` | Running llama.cpp, lending memory |
| `server.go` | Device-to-device and local APIs |
| `install.go` | Engine download |
| `ui.html` | The page |

Test with `go test ./...`.
