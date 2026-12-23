package main

// Models are .gguf files in the models folder. Their header says what they are
// for and how much memory they need.

import (
	"bufio"
	"encoding/binary"
	"errors"
	"io"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"sync"
	"time"
)

type Model struct {
	Name  string `json:"name"` // file name without .gguf
	Kind  string `json:"kind"` // "chat" or "embedding"
	Bytes int64  `json:"bytes"`
	Need  int64  `json:"need"` // memory to run it, including conversation space
	Ctx   int    `json:"ctx"`
}

// ponytail: single-file models only. Support multi-part downloads when someone
// needs a model over 50 GB, which is where publishers start splitting.
var multipart = regexp.MustCompile(`-\d{5}-of-\d{5}$`)

type modelDir struct {
	path   string
	maxCtx int
	mu     sync.Mutex
	cache  map[string]cachedModel
}

type cachedModel struct {
	size int64
	mod  time.Time
	m    *Model // nil when the file is not a usable model
}

func (d *modelDir) list() []Model {
	d.mu.Lock()
	defer d.mu.Unlock()
	out := []Model{}
	files, _ := filepath.Glob(filepath.Join(d.path, "*.gguf"))
	for _, f := range files {
		fi, err := os.Stat(f)
		name := strings.TrimSuffix(filepath.Base(f), ".gguf")
		if err != nil || multipart.MatchString(name) {
			continue
		}
		c, ok := d.cache[f]
		if !ok || c.size != fi.Size() || !c.mod.Equal(fi.ModTime()) {
			c = cachedModel{size: fi.Size(), mod: fi.ModTime()}
			if m, err := readModel(f, fi.Size(), d.maxCtx); err == nil {
				m.Name = name
				c.m = m
			}
			d.cache[f] = c
		}
		if c.m != nil {
			out = append(out, *c.m)
		}
	}
	return out
}

func (d *modelDir) find(name string) (Model, string, bool) {
	for _, m := range d.list() {
		if m.Name == name {
			return m, filepath.Join(d.path, name+".gguf"), true
		}
	}
	return Model{}, "", false
}

// validName keeps names sent by other devices inside the models folder.
func validName(n string) bool {
	return n != "" && len(n) < 200 && !strings.HasPrefix(n, ".") && !strings.ContainsAny(n, "/\\:\x00")
}

func readModel(path string, size int64, maxCtx int) (*Model, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	kv, err := readGGUF(f)
	if err != nil {
		return nil, err
	}
	arch, _ := kv["general.architecture"].(string)
	kind, _ := kv["general.type"].(string)
	if arch == "" || arch == "clip" || (kind != "" && kind != "model") {
		return nil, errors.New("not a standalone model")
	}
	num := func(key string) int64 { n, _ := kv[arch+"."+key].(int64); return n }

	m := &Model{Kind: "chat", Bytes: size, Ctx: int(num("context_length"))}
	if _, ok := kv[arch+".pooling_type"]; ok || strings.Contains(arch, "bert") {
		m.Kind = "embedding"
	}
	if m.Ctx <= 0 || m.Ctx > maxCtx {
		m.Ctx = maxCtx
	}
	m.Need = size + size/10 + 200<<20
	if heads := num("attention.head_count"); m.Kind == "chat" && heads > 0 {
		kvHeads := num("attention.head_count_kv")
		if kvHeads == 0 {
			kvHeads = heads
		}
		// two 16-bit values per layer, per shared attention head, per token
		m.Need += num("block_count") * num("embedding_length") / heads * kvHeads * int64(m.Ctx) * 4
	}
	return m, nil
}

// readGGUF returns the scalar metadata; arrays (mostly vocabulary) are skipped.
func readGGUF(r io.Reader) (map[string]any, error) {
	br := bufio.NewReaderSize(r, 1<<20)
	var err error
	bad := errors.New("not a readable GGUF file")
	u := func(n int) uint64 { // little-endian unsigned
		var b [8]byte
		if err == nil {
			_, err = io.ReadFull(br, b[:n])
		}
		return binary.LittleEndian.Uint64(b[:])
	}
	str := func() string {
		n := u(8)
		if err != nil || n > 8<<20 {
			err = errors.Join(err, bad)
			return ""
		}
		b := make([]byte, n)
		_, err = io.ReadFull(br, b)
		return string(b)
	}
	width := map[uint64]int{0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

	if u(4) != 0x46554747 || u(4) < 2 { // "GGUF"
		return nil, bad
	}
	u(8) // tensor count
	count := u(8)
	kv := map[string]any{}
	for i := uint64(0); i < count && err == nil; i++ {
		key, typ := str(), u(4)
		switch w, scalar := width[typ]; {
		case scalar:
			v := u(w)
			if typ != 6 && typ != 12 { // floats are never needed
				kv[key] = int64(v)
			}
		case typ == 8:
			kv[key] = str()
		case typ == 9:
			elem, n := u(4), u(8)
			if w, ok := width[elem]; ok && n < 1<<32 {
				if err == nil {
					_, err = io.CopyN(io.Discard, br, int64(n)*int64(w))
				}
			} else if elem == 8 {
				for j := uint64(0); j < n && err == nil; j++ {
					str()
				}
			} else {
				return nil, bad
			}
		default:
			return nil, bad
		}
	}
	return kv, err
}
