package main

import (
	"archive/zip"
	"bytes"
	"encoding/binary"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

const giB = int64(1) << 30

func node(id string, capGB int64, p Proc, models ...Model) Status {
	return Status{ID: id, Name: id, Cap: capGB * giB, Engine: "v1", CanLend: true, Models: models,
		HW: Hardware{GPUs: []Proc{p}, CPU: Proc{Name: "cpu", BW: 40, TF: 0.3, MemMB: 16384}}}
}

func gpu(name string, memMB int) Proc { p := rateGPU(name); p.MemMB = memMB; return p }

func TestPlan(t *testing.T) {
	small := Model{Name: "small", Kind: "chat", Bytes: 2 * giB, Need: 3 * giB}
	big := Model{Name: "big", Kind: "chat", Bytes: 20 * giB, Need: 24 * giB}
	pc := node("pc", 21, gpu("NVIDIA GeForce RTX 4090", 24564), small, big)
	mac := node("mac", 14, gpu("Apple M4", 16384), small)
	job := Job{Kind: "chat", In: 100, Out: 300}

	if c := plan([]Status{mac, pc}, small, job)[0]; c.ID != "pc" || c.Split != nil {
		t.Errorf("fast GPU should win alone, got %+v", c)
	}
	busy := pc
	busy.Inflight = 20
	if c := plan([]Status{mac, busy}, small, job)[0]; c.ID != "mac" {
		t.Errorf("a queue should push work to the idle device, got %+v", c)
	}
	slow := pc
	slow.Perf = map[string]Perf{"small": {Read: 1, Write: 1}}
	if c := plan([]Status{mac, slow}, small, job)[0]; c.ID != "mac" {
		t.Errorf("measured speed should override the estimate, got %+v", c)
	}
	if c := plan([]Status{mac, pc}, big, job)[0]; !c.OK || c.ID != "pc" || len(c.Split) != 1 || c.Split[0] != "mac" {
		t.Errorf("oversized model should be shared, hosted where the file is, got %+v", c)
	}
	oldEngine := mac
	oldEngine.Engine = "v0"
	if c := plan([]Status{oldEngine, pc}, big, job)[0]; c.OK {
		t.Errorf("different engine builds must not share, got %+v", c)
	}
	lent := pc
	lent.Lent = true
	if c := plan([]Status{mac, lent}, small, job)[0]; c.ID != "mac" {
		t.Errorf("a device on loan should be skipped, got %+v", c)
	}
	held := pc
	held.Loaded = []Loaded{{Model: "big", Split: []string{"mac"}, Ready: true}}
	macLent := mac
	macLent.Lent = true
	if c := plan([]Status{macLent, held}, big, job)[0]; !c.OK || len(c.Split) != 1 {
		t.Errorf("a shared model should be reused, got %+v", c)
	}
	if c := plan([]Status{held}, big, job)[0]; c.OK {
		t.Errorf("sharing partner offline: should not be runnable, got %+v", c)
	}
}

func TestStrengthsDependOnProcessor(t *testing.T) {
	// One has more memory bandwidth, the other more compute.
	nodes := []Status{node("wide", 100, Proc{BW: 800, TF: 10, MemMB: 98304}), node("quick", 14, Proc{BW: 400, TF: 50, MemMB: 16384})}
	best := map[string]string{}
	for _, s := range strengths(nodes) {
		best[s.Key] = s.Best
	}
	if best["chat"] != "wide" || best["read"] != "quick" {
		t.Errorf("want bandwidth to win chat and compute to win reading, got %v", best)
	}
}

func TestParseGPUs(t *testing.T) {
	got := parseGPUs("Available devices:\n  MTL0: Apple M3 (5461 MiB, 5460 MiB free)\n  BLAS: Accelerate (0 MiB, 0 MiB free)\n" +
		"  Vulkan0: NVIDIA GeForce RTX 3060 (12288 MiB, 11000 MiB free)\r\n  Vulkan1: llvmpipe (LLVM 17.0.6, 256 bits) (31000 MiB, 31000 MiB free)\n" +
		"  Vulkan2: Intel(R) UHD Graphics 770 (16000 MiB, 15000 MiB free)\n")
	if len(got) != 3 || got[0].BW != 100 || got[1].BW != 320 || got[2].Kind != "shared-memory GPU" {
		t.Fatalf("got %+v", got)
	}
}

func TestCodes(t *testing.T) {
	code := newCode()
	same, err := parseCode(strings.ToLower(strings.ReplaceAll(code, "-", " ")))
	if err != nil || same != code {
		t.Fatalf("%q -> %q, %v", code, same, err)
	}
	for _, bad := range []string{"", "ABCD", code + "A", "1111-1111-1111-1111"} {
		if _, err := parseCode(bad); err == nil {
			t.Errorf("%q should be rejected", bad)
		}
	}
}

func testMesh(t *testing.T, id, code string) *mesh {
	ident, err := newIdentity(code)
	if err != nil {
		t.Fatal(err)
	}
	port, err := freePort()
	if err != nil {
		t.Fatal(err)
	}
	m := newMesh(id, id, port, ident, nil)
	m.status = func() Status { return Status{ID: id, Name: id} }
	if err := m.listen(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { reply(w, m.status()) })); err != nil {
		t.Fatal(err)
	}
	return m
}

func TestOnlyGroupMembersConnect(t *testing.T) {
	code := newCode()
	a, b, stranger := testMesh(t, "a", code), testMesh(t, "b", code), testMesh(t, "s", newCode())
	addr := func(m *mesh) string { s, _ := m.addrOf(m.selfID); return s }
	if err := a.check(addr(b)); err != nil {
		t.Fatal("same code should connect:", err)
	}
	if a.check(addr(stranger)) == nil || stranger.check(addr(a)) == nil {
		t.Fatal("different codes connected")
	}
	if r, err := http.Get("http://" + addr(a) + "/peer/status"); err == nil && r.StatusCode == 200 {
		t.Fatal("plain HTTP was served")
	}
	// b leaves; a's already-open connection must stop working too.
	next, _ := newIdentity(newCode())
	b.join(next)
	if a.check(addr(b)) == nil {
		t.Fatal("still connected after b changed group")
	}
}

func TestPageIsLocalOnly(t *testing.T) {
	h := (&app{}).localOnly(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {}))
	for _, c := range []struct {
		host, origin string
		want         int
	}{
		{"localhost:47880", "", 200},
		{"127.0.0.1:47880", "http://127.0.0.1:47880", 200},
		{"localhost:47880", "https://evil.example", 403},
		{"evil.example:47880", "http://evil.example:47880", 403},
	} {
		r := httptest.NewRequest("POST", "/", nil)
		r.Host = c.host
		if c.origin != "" {
			r.Header.Set("Origin", c.origin)
		}
		w := httptest.NewRecorder()
		h.ServeHTTP(w, r)
		if w.Code != c.want {
			t.Errorf("%+v: got %d", c, w.Code)
		}
	}
}

func TestReadGGUF(t *testing.T) {
	var b bytes.Buffer
	put := func(vs ...any) {
		for _, v := range vs {
			if s, ok := v.(string); ok {
				binary.Write(&b, binary.LittleEndian, uint64(len(s)))
				b.WriteString(s)
			} else {
				binary.Write(&b, binary.LittleEndian, v)
			}
		}
	}
	b.WriteString("GGUF")
	put(uint32(3), uint64(0), uint64(4),
		"general.architecture", uint32(8), "llama",
		"tokens", uint32(9), uint32(8), uint64(2), "a", "bc",
		"scores", uint32(9), uint32(6), uint64(2), float32(1), float32(2),
		"llama.block_count", uint32(4), uint32(32))
	kv, err := readGGUF(bytes.NewReader(b.Bytes()))
	if err != nil || kv["general.architecture"] != "llama" || kv["llama.block_count"] != int64(32) {
		t.Fatalf("%v %v", kv, err)
	}
	if _, err := readGGUF(bytes.NewReader(b.Bytes()[:b.Len()-2])); err == nil {
		t.Error("cut-off file should fail")
	}
	huge := append([]byte("GGUF\x03\x00\x00\x00"), bytes.Repeat([]byte{0xff}, 64)...)
	if _, err := readGGUF(bytes.NewReader(huge)); err == nil {
		t.Error("absurd lengths should fail")
	}
}

func TestValidName(t *testing.T) {
	for n, want := range map[string]bool{"llama-3.1-8b": true, "../x": false, "a/b": false, `a\b`: false, "": false, ".hidden": false} {
		if validName(n) != want {
			t.Errorf("%q", n)
		}
	}
}

func TestUnpackStaysInFolder(t *testing.T) {
	dir := t.TempDir()
	f, err := os.Create(filepath.Join(dir, "a.zip"))
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	zw := zip.NewWriter(f)
	for _, n := range []string{"llama-server.exe", "sub/ggml.dll", "../../escaped.dll"} {
		w, _ := zw.Create(n)
		w.Write([]byte(n))
	}
	zw.Close()
	if err := unpack(f, true, filepath.Join(dir, "in", "engine")); err != nil {
		t.Fatal(err)
	}
	for _, n := range []string{"llama-server.exe", "ggml.dll", "escaped.dll"} {
		if _, err := os.Stat(filepath.Join(dir, "in", "engine", n)); err != nil {
			t.Error(err)
		}
	}
	if _, err := os.Stat(filepath.Join(dir, "escaped.dll")); err == nil {
		t.Error("file escaped the engine folder")
	}
}
