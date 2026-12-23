package main

// What this device is made of, and how fast that should be at AI work.
//
// Two numbers decide nearly everything about running a language model:
//   - memory bandwidth limits how fast it writes (each new word reads the
//     whole model from memory once)
//   - raw compute limits how fast it reads a prompt (words go in parallel)
// The tables below are starting guesses. Measured speeds replace them as soon
// as a device has done real work (see Perf).

import (
	"os"
	"os/exec"
	"regexp"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"time"
)

type Proc struct {
	Name  string  `json:"name"`
	Kind  string  `json:"kind"` // "graphics card", "shared-memory GPU" or "processor"
	MemMB int     `json:"memMB"`
	BW    float64 `json:"bw"` // memory bandwidth, GB/s
	TF    float64 `json:"tf"` // compute, trillion operations/s
}

type Hardware struct {
	CPU   Proc   `json:"cpu"`
	Cores int    `json:"cores"`
	GPUs  []Proc `json:"gpus"`
}

// gpuBytes is how much model fits on the GPUs, leaving room for the desktop.
func (h Hardware) gpuBytes() int64 {
	var mb int
	for _, g := range h.GPUs {
		mb += g.MemMB
	}
	return int64(float64(mb)*0.9) << 20
}

// lendable is the default memory a device offers: GPU memory, or 60% of RAM
// if that is larger. The -mem flag overrides it.
func (h Hardware) lendable() int64 {
	return max(h.gpuBytes(), int64(float64(h.CPU.MemMB)*0.6)<<20)
}

// procFor picks which processor a model of this size would run on.
func (h Hardware) procFor(need int64) Proc {
	if len(h.GPUs) > 0 && need <= h.gpuBytes() {
		return h.GPUs[0]
	}
	// ponytail: a model that overflows the GPU is rated at CPU speed; real
	// partial offload is a bit faster, and measuring corrects it.
	return h.CPU
}

func profileCPU() Hardware {
	name, mem := cpuInfo()
	cores := runtime.NumCPU()
	return Hardware{Cores: cores, CPU: Proc{Name: name, Kind: "processor", MemMB: int(mem >> 20),
		BW: memoryBandwidth(), TF: float64(cores) * 0.03}}
}

func cpuInfo() (name string, mem int64) {
	switch runtime.GOOS {
	case "darwin":
		mem, _ = strconv.ParseInt(run("sysctl", "-n", "hw.memsize"), 10, 64)
		name = run("sysctl", "-n", "machdep.cpu.brand_string")
	case "windows":
		mem, _ = strconv.ParseInt(run("powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory"), 10, 64)
		name = run("powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor | Select-Object -First 1).Name")
	default:
		b, _ := os.ReadFile("/proc/meminfo")
		if m := regexp.MustCompile(`MemTotal:\s+(\d+) kB`).FindSubmatch(b); m != nil {
			mem, _ = strconv.ParseInt(string(m[1]), 10, 64)
			mem <<= 10
		}
		b, _ = os.ReadFile("/proc/cpuinfo")
		if m := regexp.MustCompile(`(?m)^(?:model name|Model)\s*:\s*(.+)$`).FindSubmatch(b); m != nil {
			name = string(m[1])
		}
	}
	if name == "" {
		name = runtime.GOARCH + " processor"
	}
	return strings.Join(strings.Fields(name), " "), mem
}

func run(name string, args ...string) string {
	out, _ := exec.Command(name, args...).Output()
	return strings.TrimSpace(string(out))
}

// memoryBandwidth times big copies on several cores, in GB/s.
func memoryBandwidth() float64 {
	const size, rounds = 32 << 20, 6
	workers := min(runtime.NumCPU(), 4)
	bufs := make([][2][]byte, workers)
	for i := range bufs {
		bufs[i] = [2][]byte{make([]byte, size), make([]byte, size)}
		copy(bufs[i][0], bufs[i][1]) // touch pages first
	}
	var wg sync.WaitGroup
	start := time.Now()
	for _, b := range bufs {
		wg.Go(func() {
			for range rounds {
				copy(b[0], b[1])
			}
		})
	}
	wg.Wait()
	return float64(2*size*rounds*workers) / time.Since(start).Seconds() / 1e9
}

var deviceLine = regexp.MustCompile(`(?m)^\s+(\w+): (.+) \((\d+) MiB, \d+ MiB free\)\s*$`)

// parseGPUs reads `llama-server --list-devices`. Asking the engine beats
// asking the OS: it only lists hardware the engine can really use.
func parseGPUs(out string) []Proc {
	var gpus []Proc
	for _, m := range deviceLine.FindAllStringSubmatch(out, -1) {
		mb, _ := strconv.Atoi(m[3])
		if mb == 0 || softwareGPU.MatchString(m[2]) {
			continue
		}
		p := rateGPU(m[2])
		p.MemMB = mb
		gpus = append(gpus, p)
	}
	return gpus
}

var (
	softwareGPU = regexp.MustCompile(`(?i)llvmpipe|swiftshader|basic render`)
	appleChip   = regexp.MustCompile(`Apple M(\d+)(?: (Pro|Max|Ultra))?`)
	nvidiaRTX   = regexp.MustCompile(`RTX\s*(?:A)?\d{1,2}(\d)0\b`)
	nvidiaAny   = regexp.MustCompile(`(?i)nvidia|geforce|tesla|quadro`)
	amdCard     = regexp.MustCompile(`(?i)radeon (rx|pro|vii)|instinct`)
	intelCard   = regexp.MustCompile(`(?i)\barc\b.*\b[ab]\d{2,3}`)
	integrated  = regexp.MustCompile(`(?i)intel|radeon|adreno|mali|graphics`)
)

func rateGPU(name string) Proc {
	p := Proc{Name: name, Kind: "graphics card"}
	if m := appleChip.FindStringSubmatch(name); m != nil {
		gen, _ := strconv.Atoi(m[1])
		base := [][2]float64{{68, 2.6}, {100, 3.6}, {100, 3.5}, {120, 4.3}, {153, 5}}
		b := base[min(max(gen, 1), len(base))-1]
		k := map[string]float64{"": 1, "Pro": 2, "Max": 4, "Ultra": 8}[m[2]]
		p.Kind, p.BW, p.TF = "shared-memory GPU", b[0]*k, b[1]*k
		return p
	}
	if m := nvidiaRTX.FindStringSubmatch(name); m != nil {
		if v, ok := map[string][2]float64{"9": {1000, 80}, "8": {850, 45}, "7": {500, 30}, "6": {320, 15}, "5": {200, 8}}[m[1]]; ok {
			p.BW, p.TF = v[0], v[1]
			return p
		}
	}
	switch {
	case nvidiaAny.MatchString(name):
		p.BW, p.TF = 300, 10
	case amdCard.MatchString(name):
		p.BW, p.TF = 400, 18
	case intelCard.MatchString(name):
		p.BW, p.TF = 400, 12
	case integrated.MatchString(name):
		p.Kind, p.BW, p.TF = "shared-memory GPU", 60, 1.5
	default:
		p.BW, p.TF = 100, 3
	}
	return p
}
