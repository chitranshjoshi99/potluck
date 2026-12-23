// Potluck pools the computers on a Wi-Fi network to run AI models.
package main

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"log"
	"net/http"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"sync"
	"syscall"
	"time"
)

var quietLog = log.New(io.Discard, "", 0)

// Status is everything a device tells its group about itself.
type Status struct {
	ID       string             `json:"id"`
	Name     string             `json:"name"`
	OS       string             `json:"os"`
	HW       Hardware           `json:"hw"`
	Cap      int64              `json:"cap"`    // memory offered, bytes
	Engine   string             `json:"engine"` // version, "" when missing
	CanLend  bool               `json:"canLend"`
	Lent     bool               `json:"lent"`
	Models   []Model            `json:"models"`
	Loaded   []Loaded           `json:"loaded"`
	Inflight int                `json:"inflight"`
	Perf     map[string]Perf    `json:"perf"`
	Pulls    map[string]float64 `json:"pulls"` // models being copied here, 0..1
	Peers    []string           `json:"peers"`
	RTTms    float64            `json:"rttMs"` // filled in by the device asking
}

type Loaded struct {
	Model string   `json:"model"`
	Need  int64    `json:"need"`
	Split []string `json:"split"`
	Ready bool     `json:"ready"`
}

func (s Status) model(name string) (Model, bool) {
	i := slices.IndexFunc(s.Models, func(m Model) bool { return m.Name == name })
	if i < 0 {
		return Model{}, false
	}
	return s.Models[i], true
}

func (s Status) loaded(name string) (split []string, ok bool) {
	for _, l := range s.Loaded {
		if l.Model == name {
			return l.Split, true
		}
	}
	return nil, false
}

type config struct {
	ID    string          `json:"id"`
	Code  string          `json:"code"`
	Addrs []string        `json:"addrs"`
	Perf  map[string]Perf `json:"perf"`
}

type app struct {
	dir    string
	uiPort int
	memGB  float64
	mesh   *mesh
	engine *engine

	mu         sync.Mutex
	cfg        config
	hw         Hardware
	pulls      map[string]float64
	mine       map[string]int // jobs we've sent out, by device ID
	jobs       []jobRecord
	installing bool
	probed     bool // finished looking at the hardware
}

func main() {
	home, _ := os.UserHomeDir()
	host, _ := os.Hostname()
	host = strings.TrimSuffix(strings.TrimSuffix(host, ".local"), ".lan")
	dir := flag.String("dir", filepath.Join(home, ".potluck"), "where settings, models and the engine live")
	name := flag.String("name", host, "what other devices call this one")
	port := flag.Int("port", 47801, "port other devices connect to")
	uiPort := flag.Int("ui", 47880, "port for the page and API on this device")
	memGB := flag.Float64("mem", 0, "memory to offer in GB (default: what the hardware suggests)")
	maxCtx := flag.Int("ctx", 8192, "longest conversation in tokens; higher needs more memory")
	idle := flag.Duration("idle", 5*time.Minute, "unload models unused for this long")
	engineDir := flag.String("engine", "", "folder containing llama-server, if you installed it yourself")
	open := flag.Bool("open", true, "open the page in a browser")
	flag.Parse()

	a := &app{dir: *dir, uiPort: *uiPort, memGB: *memGB, pulls: map[string]float64{}, mine: map[string]int{}}
	models := filepath.Join(*dir, "models")
	check(os.MkdirAll(models, 0o755))
	check(a.loadConfig())
	id, err := newIdentity(a.cfg.Code)
	check(err)

	a.mesh = newMesh(a.cfg.ID, *name, *port, id, a.cfg.Addrs)
	a.mesh.status = a.status
	a.engine = &engine{selfID: a.cfg.ID, cap: a.capacity, tunnel: a.mesh.tunnel, procs: map[string]*proc{},
		models: &modelDir{path: models, maxCtx: *maxCtx, cache: map[string]cachedModel{}}}
	// In the background: the first run of the engine can take a minute while
	// the operating system scans it, and the page should be up meanwhile.
	go func() {
		hw := profileCPU()
		a.mu.Lock()
		a.hw = hw
		a.mu.Unlock()
		gpus := a.engine.locate(*engineDir, filepath.Join(*dir, "engine"))
		a.mu.Lock()
		a.hw.GPUs, a.probed = gpus, true
		a.mu.Unlock()
	}()

	check(a.mesh.listen(a.peerRoutes()))
	ui := &http.Server{Addr: fmt.Sprintf("127.0.0.1:%d", *uiPort), Handler: a.uiRoutes(), ReadHeaderTimeout: 10 * time.Second}
	go func() { check(ui.ListenAndServe()) }()
	go a.mesh.run()
	go func() {
		for range time.Tick(time.Second) {
			a.engine.unloadIdle(*idle)
		}
	}()

	url := fmt.Sprintf("http://localhost:%d", *uiPort)
	fmt.Printf("Potluck is running on %s\n  Page:      %s\n  Join code: %s\n  Models:    %s\n", *name, url, a.cfg.Code, models)
	if *open {
		openBrowser(url)
	}

	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM, syscall.SIGHUP) // SIGHUP: terminal window closed
	defer stop()
	<-ctx.Done()
	a.engine.stopAll()
}

func check(err error) {
	if err != nil {
		fmt.Fprintln(os.Stderr, "Potluck can't start:", err)
		os.Exit(1)
	}
}

func openBrowser(url string) {
	switch runtime.GOOS {
	case "darwin":
		exec.Command("open", url).Start()
	case "windows":
		exec.Command("rundll32", "url.dll,FileProtocolHandler", url).Start()
	default:
		exec.Command("xdg-open", url).Start()
	}
}

func (a *app) loadConfig() error {
	b, err := os.ReadFile(filepath.Join(a.dir, "config.json"))
	if err == nil {
		if err := json.Unmarshal(b, &a.cfg); err != nil {
			return fmt.Errorf("config.json is damaged: %w", err)
		}
	} else if !os.IsNotExist(err) {
		return err
	}
	if a.cfg.ID == "" {
		b := make([]byte, 8)
		rand.Read(b)
		a.cfg.ID = hex.EncodeToString(b)
	}
	if a.cfg.Code == "" {
		a.cfg.Code = newCode()
	}
	if a.cfg.Perf == nil {
		a.cfg.Perf = map[string]Perf{}
	}
	return a.saveLocked()
}

// saveLocked writes settings privately: the join code is a password.
func (a *app) saveLocked() error {
	b, _ := json.MarshalIndent(a.cfg, "", "  ")
	tmp := filepath.Join(a.dir, "config.json.tmp")
	if err := os.WriteFile(tmp, b, 0o600); err != nil {
		return err
	}
	return os.Rename(tmp, filepath.Join(a.dir, "config.json"))
}

func (a *app) capacity() int64 {
	if a.memGB > 0 {
		return int64(a.memGB * (1 << 30))
	}
	a.mu.Lock()
	defer a.mu.Unlock()
	return a.hw.lendable()
}

func (a *app) status() Status {
	st := Status{ID: a.mesh.selfID, Name: a.mesh.name, OS: runtime.GOOS, Cap: a.capacity(),
		Models: a.engine.models.list(), Loaded: []Loaded{}, Perf: map[string]Perf{}, Pulls: map[string]float64{},
		Peers: a.mesh.peerAddrs()}

	a.mu.Lock()
	st.HW = a.hw
	for k, v := range a.cfg.Perf {
		st.Perf[k] = v
	}
	for k, v := range a.pulls {
		st.Pulls[k] = v
	}
	a.mu.Unlock()

	e := a.engine
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.dir != "" {
		st.Engine = e.version
	}
	st.CanLend = e.canLend()
	st.Lent = e.lend != nil && e.lend.conns > 0
	for _, p := range e.procs {
		st.Loaded = append(st.Loaded, Loaded{p.model.Name, p.model.Need, p.split, p.loaded()})
		st.Inflight += p.inflight
	}
	slices.SortFunc(st.Loaded, func(a, b Loaded) int { return strings.Compare(a.Model, b.Model) })
	return st
}

// nodes is the group as the scheduler should see it. Statuses are up to two
// seconds old, so jobs we just handed out are counted here; otherwise a burst
// of requests would all land on the same device.
func (a *app) nodes() []Status { return a.countMine(a.mesh.nodes()) }

func (a *app) countMine(nodes []Status) []Status {
	a.mu.Lock()
	defer a.mu.Unlock()
	for i := range nodes {
		nodes[i].Inflight = max(nodes[i].Inflight, a.mine[nodes[i].ID])
	}
	return nodes
}
