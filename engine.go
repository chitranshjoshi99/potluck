package main

// Runs llama.cpp: one llama-server per loaded model, and one ggml-rpc-server
// when this device lends its memory to a model running on another device.

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"
)

type tail struct { // last few KB of an engine's log, for error messages
	mu sync.Mutex
	b  []byte
}

func (t *tail) Write(p []byte) (int, error) {
	t.mu.Lock()
	defer t.mu.Unlock()
	t.b = append(t.b, p...)
	if len(t.b) > 8192 {
		t.b = slices.Clone(t.b[len(t.b)-4096:])
	}
	return len(p), nil
}

func (t *tail) reason() string {
	t.mu.Lock()
	defer t.mu.Unlock()
	lines := strings.Split(strings.TrimSpace(string(t.b)), "\n")
	for _, l := range slices.Backward(lines) {
		if low := strings.ToLower(l); strings.Contains(low, "error") || strings.Contains(low, "failed") {
			return clip(strings.TrimSpace(l), 300)
		}
	}
	return clip(strings.TrimSpace(lines[len(lines)-1]), 300)
}

type proc struct {
	model    Model
	split    []string // IDs of the devices sharing this model
	port     int
	cmd      *exec.Cmd
	log      tail
	inflight int
	used     time.Time
	ready    chan struct{} // closed once loading finished or failed
	exited   chan struct{}
	err      error // valid after ready
}

func (p *proc) loaded() bool {
	select {
	case <-p.ready:
		return p.err == nil
	default:
		return false
	}
}

type lender struct { // our memory, on loan to one model elsewhere
	lease  string
	port   int
	cmd    *exec.Cmd
	conns  int
	idle   *time.Timer
	exited chan struct{}
}

type engine struct {
	models *modelDir
	selfID string
	cap    func() int64
	tunnel func(ctx context.Context, id, lease string) (net.Conn, io.Reader, error)

	mu      sync.Mutex
	dir     string // where the binaries are; "" when not installed
	version string
	procs   map[string]*proc
	lend    *lender
}

var errBusy = errors.New("this device's memory is in use by another model, try again shortly")

func exe(name string) string {
	if runtime.GOOS == "windows" {
		return name + ".exe"
	}
	return name
}

// locate finds the engine and returns the GPUs it can use.
func (e *engine) locate(dirs ...string) []Proc {
	if p, err := exec.LookPath("llama-server"); err == nil {
		dirs = append(dirs, filepath.Dir(p))
	}
	for _, d := range dirs {
		bin := filepath.Join(d, exe("llama-server"))
		if d == "" {
			continue
		}
		if _, err := os.Stat(bin); err != nil {
			continue
		}
		out, err := exec.Command(bin, "--version").CombinedOutput()
		if err != nil {
			fmt.Printf("Skipping engine in %s: %v\n", d, err)
			continue
		}
		version := "unknown"
		for l := range strings.Lines(string(out)) {
			if strings.HasPrefix(l, "version:") {
				version = strings.TrimSpace(strings.TrimPrefix(l, "version:"))
			}
		}
		e.mu.Lock()
		e.dir, e.version = d, version
		e.mu.Unlock()
		devs, _ := exec.Command(bin, "--list-devices").CombinedOutput()
		return parseGPUs(string(devs))
	}
	return nil
}

func (e *engine) canLend() bool {
	_, err := os.Stat(filepath.Join(e.dir, exe("ggml-rpc-server")))
	return e.dir != "" && err == nil
}

// acquire returns a ready engine for the model, loading it if needed. The
// caller must call release when finished with it.
func (e *engine) acquire(ctx context.Context, name string, split []string) (*proc, error) {
	m, path, ok := e.models.find(name)
	if !ok {
		return nil, errors.New("this device doesn't have " + name)
	}
	// Check every partner first: llama.cpp ignores ones it can't reach and
	// would quietly load the whole model here, past our memory limit. Done
	// without the lock, so two devices sharing with each other can't deadlock.
	for _, id := range split {
		conn, _, err := e.tunnel(ctx, id, e.selfID+"/"+name)
		if err != nil {
			return nil, fmt.Errorf("a device sharing this model isn't available: %w", err)
		}
		conn.Close()
	}
	e.mu.Lock()
	p := e.procs[name]
	if p != nil && !slices.Equal(p.split, split) {
		if p.inflight > 0 {
			e.mu.Unlock()
			return nil, errBusy
		}
		e.stopLocked(p)
		p = nil
	}
	if p == nil {
		var err error
		if err = e.makeRoomLocked(m, len(split) > 0); err == nil {
			p, err = e.startLocked(m, path, split)
		}
		if err != nil {
			e.mu.Unlock()
			return nil, err
		}
	}
	p.inflight++
	p.used = time.Now()
	e.mu.Unlock()

	select {
	case <-p.ready:
	case <-ctx.Done():
		e.release(p)
		return nil, ctx.Err()
	}
	if p.err != nil {
		e.release(p)
		return nil, p.err
	}
	return p, nil
}

func (e *engine) release(p *proc) {
	e.mu.Lock()
	defer e.mu.Unlock()
	p.inflight--
	p.used = time.Now()
}

// makeRoomLocked unloads the longest-unused idle models until m fits.
func (e *engine) makeRoomLocked(m Model, all bool) error {
	if e.dir == "" {
		return errors.New("the AI engine isn't installed on this device")
	}
	if e.lend != nil && e.lend.conns > 0 {
		return errors.New("this device's memory is on loan to another device")
	}
	e.stopLendLocked(e.lend)
	for {
		var used int64
		var oldest *proc
		for _, p := range e.procs {
			used += p.model.Need
			if p.inflight == 0 && p.loaded() && (oldest == nil || p.used.Before(oldest.used)) {
				oldest = p
			}
		}
		if used == 0 || (!all && used+m.Need <= e.cap()) {
			return nil
		}
		if oldest == nil {
			return errBusy
		}
		e.stopLocked(oldest)
	}
}

func (e *engine) startLocked(m Model, path string, split []string) (*proc, error) {
	port, err := freePort()
	if err != nil {
		return nil, err
	}
	p := &proc{model: m, split: split, port: port, used: time.Now(), ready: make(chan struct{}), exited: make(chan struct{})}
	ctx := strconv.Itoa(m.Ctx)
	// -cram: the default prompt cache may take 8 GB of RAM, too much to borrow quietly
	args := []string{"-m", path, "--host", "127.0.0.1", "--port", strconv.Itoa(port), "--no-ui", "--offline", "-cram", "256"}
	if m.Kind == "embedding" {
		args = append(args, "--embeddings", "-c", ctx, "-b", ctx, "-ub", ctx, "-np", "1")
	} else {
		args = append(args, "-c", ctx)
	}

	// Each sharing device appears to llama.cpp as a local port; the bytes
	// travel through our encrypted tunnel. How much each device holds is
	// llama.cpp's default: in proportion to its memory.
	var listeners []net.Listener
	closeAll := func() {
		for _, l := range listeners {
			l.Close()
		}
	}
	var endpoints []string
	for _, id := range split {
		ln, err := net.Listen("tcp", "127.0.0.1:0")
		if err != nil {
			closeAll()
			return nil, err
		}
		listeners = append(listeners, ln)
		endpoints = append(endpoints, ln.Addr().String())
		go func() {
			for {
				local, err := ln.Accept()
				if err != nil {
					return
				}
				go func() {
					remote, br, err := e.tunnel(context.Background(), id, e.selfID+"/"+m.Name)
					if err != nil {
						fmt.Fprintf(&p.log, "error: sharing device: %v\n", err)
						local.Close()
						return
					}
					splice(local, local, remote, br)
				}()
			}
		}()
	}
	if len(endpoints) > 0 {
		args = append(args, "--rpc", strings.Join(endpoints, ","))
	}

	p.cmd = exec.Command(filepath.Join(e.dir, exe("llama-server")), args...)
	p.cmd.Stdout, p.cmd.Stderr = &p.log, &p.log
	if err := p.cmd.Start(); err != nil {
		closeAll()
		return nil, err
	}
	e.procs[m.Name] = p
	go func() {
		p.cmd.Wait()
		closeAll()
		e.mu.Lock()
		if e.procs[m.Name] == p {
			delete(e.procs, m.Name)
		}
		e.mu.Unlock()
		close(p.exited)
	}()
	go func() {
		defer close(p.ready)
		deadline := time.After(10 * time.Minute) // large models over Wi-Fi are slow
		for {
			select {
			case <-p.exited:
				p.err = errors.New("couldn't load " + m.Name + ": " + p.log.reason())
				return
			case <-deadline:
				p.cmd.Process.Kill()
				p.err = errors.New("loading " + m.Name + " took over 10 minutes")
				return
			case <-time.After(150 * time.Millisecond):
			}
			if resp, err := localHTTP.Get(fmt.Sprintf("http://127.0.0.1:%d/health", port)); err == nil {
				resp.Body.Close()
				if resp.StatusCode == http.StatusOK {
					return
				}
			}
		}
	}()
	return p, nil
}

var localHTTP = &http.Client{Timeout: 5 * time.Second, Transport: &http.Transport{Proxy: nil}}

func (e *engine) stopLocked(p *proc) {
	delete(e.procs, p.model.Name)
	p.cmd.Process.Kill()
}

func (e *engine) stopLendLocked(l *lender) {
	if l != nil && e.lend == l {
		l.cmd.Process.Kill()
		e.lend = nil
	}
}

// unloadIdle gives memory back, here and on any devices sharing a model.
func (e *engine) unloadIdle(after time.Duration) {
	e.mu.Lock()
	defer e.mu.Unlock()
	for _, p := range e.procs {
		if p.inflight == 0 && p.loaded() && time.Since(p.used) > after {
			e.stopLocked(p)
		}
	}
}

func (e *engine) stopAll() {
	e.mu.Lock()
	defer e.mu.Unlock()
	for _, p := range e.procs {
		e.stopLocked(p)
	}
	e.stopLendLocked(e.lend)
}

// serveLoan connects one tunnel from another device to our RPC server,
// starting it on first use. One model at a time: the RPC server gives every
// client access to all of its memory.
func (e *engine) serveLoan(w http.ResponseWriter, r *http.Request) {
	l, err := e.borrow(r.Header.Get("X-Lease"))
	if err != nil {
		http.Error(w, err.Error(), http.StatusConflict)
		return
	}
	defer e.returnLoan(l)
	local, err := net.Dial("tcp", fmt.Sprintf("127.0.0.1:%d", l.port))
	if err != nil {
		http.Error(w, err.Error(), http.StatusBadGateway)
		return
	}
	remote, rw, err := w.(http.Hijacker).Hijack()
	if err != nil {
		local.Close()
		return
	}
	io.WriteString(remote, "HTTP/1.1 101 Switching Protocols\r\nConnection: Upgrade\r\nUpgrade: potluck-rpc\r\n\r\n")
	splice(remote, rw, local, local)
}

func (e *engine) borrow(lease string) (*lender, error) {
	e.mu.Lock()
	defer e.mu.Unlock()
	if !e.canLend() {
		return nil, errors.New("this device's engine can't share memory")
	}
	if e.lend != nil && e.lend.lease != lease {
		if e.lend.conns > 0 {
			return nil, errors.New("this device is already sharing memory with another model")
		}
		e.stopLendLocked(e.lend)
	}
	if e.lend == nil {
		for _, p := range e.procs {
			if p.inflight > 0 || !p.loaded() {
				return nil, errBusy
			}
		}
		for _, p := range e.procs {
			e.stopLocked(p)
		}
		port, err := freePort()
		if err != nil {
			return nil, err
		}
		// Loopback only: this server has no authentication of its own.
		cmd := exec.Command(filepath.Join(e.dir, exe("ggml-rpc-server")), "-H", "127.0.0.1", "-p", strconv.Itoa(port))
		if err := cmd.Start(); err != nil {
			return nil, err
		}
		l := &lender{lease: lease, port: port, cmd: cmd, exited: make(chan struct{})}
		go func() {
			cmd.Wait()
			close(l.exited)
			e.mu.Lock()
			if e.lend == l {
				e.lend = nil
			}
			e.mu.Unlock()
		}()
		if err := waitPort(port, l.exited); err != nil {
			cmd.Process.Kill()
			return nil, err
		}
		e.lend = l
	}
	l := e.lend
	l.conns++
	if l.idle != nil {
		l.idle.Stop()
	}
	return l, nil
}

func (e *engine) returnLoan(l *lender) {
	e.mu.Lock()
	defer e.mu.Unlock()
	if l.conns--; l.conns == 0 {
		l.idle = time.AfterFunc(20*time.Second, func() {
			e.mu.Lock()
			defer e.mu.Unlock()
			if l.conns == 0 {
				e.stopLendLocked(l)
			}
		})
	}
}

func waitPort(port int, exited chan struct{}) error {
	for range 150 {
		if c, err := net.Dial("tcp", fmt.Sprintf("127.0.0.1:%d", port)); err == nil {
			c.Close()
			return nil
		}
		select {
		case <-exited:
			return errors.New("the memory-sharing server stopped while starting")
		case <-time.After(100 * time.Millisecond):
		}
	}
	return errors.New("the memory-sharing server didn't start")
}

func freePort() (int, error) {
	l, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		return 0, err
	}
	defer l.Close()
	return l.Addr().(*net.TCPAddr).Port, nil
}
