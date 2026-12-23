package main

// Decides which device does a job: estimate how long each one would take, pick
// the shortest. Everything here is pure, so it can be tested without hardware.

import (
	"cmp"
	"fmt"
	"math"
	"slices"
	"strings"
)

type Job struct {
	Kind    string // "chat" or "embedding"
	In, Out int    // tokens to read and to write
	Pin     string // only this device ID
	Split   bool   // share across devices even if one could manage
}

// Perf is measured speed for one model on one device, tokens per second.
type Perf struct {
	Read  float64 `json:"read"`
	Write float64 `json:"write"`
}

type Choice struct {
	ID    string   `json:"id"`
	Name  string   `json:"name"`
	Split []string `json:"split,omitempty"` // other device IDs sharing the model
	Secs  float64  `json:"secs"`
	OK    bool     `json:"ok"`
	Why   string   `json:"why"`
}

// speed is measured where we have it, otherwise derived from the processor.
func speed(n Status, m Model) (pf Perf, measured bool) {
	p := n.HW.procFor(m.Need)
	size := float64(m.Bytes)
	// 0.7 and 0.2 fit published llama.cpp results for 4-bit 7B models on
	// Apple M-series and RTX cards; expect to be off by up to 2x elsewhere.
	pf = Perf{Read: p.TF * 1e12 * 0.2 / size, Write: p.BW * 1e9 * 0.7 / size}
	if got, ok := n.Perf[m.Name]; ok {
		if got.Read > 0 {
			pf.Read = got.Read
		}
		if got.Write > 0 {
			pf.Write, measured = got.Write, true
		}
	}
	return Perf{max(pf.Read, 0.01), max(pf.Write, 0.01)}, measured
}

func workSecs(pf Perf, j Job) float64 {
	s := float64(j.In) / pf.Read
	if j.Kind != "embedding" {
		s += float64(j.Out) / pf.Write
	}
	return s
}

// plan ranks devices for a job, best first. Devices that can't do it come
// last, with the reason.
func plan(nodes []Status, m Model, j Job) []Choice {
	var out []Choice
	for _, n := range nodes {
		if j.Pin != "" && n.ID != j.Pin {
			continue
		}
		c := Choice{ID: n.ID, Name: n.Name}
		_, hasModel := n.model(m.Name)
		held, isLoaded := n.loaded(m.Name)
		switch {
		case n.Engine == "":
			c.Why = "needs the AI engine installed"
		case !hasModel:
			c.Why = "doesn't have this model"
		case isLoaded && len(held) > 0 && online(nodes, held):
			// Already spread over several devices: keep using it that way.
			c.OK, c.Split = true, held
			c.Secs = splitSecs(nodes, n, held, m, j)
			c.Why = "already loaded across " + names(nodes, append([]string{n.ID}, held...))
		case j.Split:
			c.Why = "sharing was requested"
		case n.Lent:
			c.Why = "its memory is on loan to another device"
		case m.Need > n.Cap:
			c.Why = fmt.Sprintf("needs %s, offers %s", gb(m.Need), gb(n.Cap))
		default:
			pf, measured := speed(n, m)
			c.OK = true
			c.Secs = workSecs(pf, j) * float64(1+n.Inflight)
			basis := "estimated from its " + n.HW.procFor(m.Need).Name
			if measured {
				basis = "measured on this device"
			}
			c.Why = fmt.Sprintf("fastest at about %.0f words a second, %s", pf.Write*0.75, basis)
			if j.Kind == "embedding" {
				c.Why = "reads fastest, " + basis
			}
			if !isLoaded {
				c.Secs += loadSecs(m)
			}
			if n.Inflight > 0 {
				c.Why += fmt.Sprintf(", %d jobs ahead", n.Inflight)
			}
		}
		out = append(out, c)
	}
	slices.SortStableFunc(out, func(a, b Choice) int {
		if a.OK != b.OK {
			return cmp.Compare(b2i(b.OK), b2i(a.OK))
		}
		return cmp.Compare(a.Secs, b.Secs)
	})
	if len(out) > 0 && !out[0].OK {
		if c, ok := shareOut(nodes, m, j); ok {
			out = append([]Choice{c}, slices.DeleteFunc(out, func(o Choice) bool { return o.ID == c.ID })...)
		}
	}
	return out
}

// shareOut spreads a model over several devices. Only used when no single
// device can hold it: every word then crosses the network, which is slower.
func shareOut(nodes []Status, m Model, j Job) (Choice, bool) {
	byCap := slices.Clone(nodes)
	slices.SortStableFunc(byCap, func(a, b Status) int { return cmp.Compare(b.Cap, a.Cap) })
	for _, host := range byCap {
		_, has := host.model(m.Name)
		if !has || host.Engine == "" || host.Lent || (j.Pin != "" && host.ID != j.Pin) {
			continue
		}
		total, split := host.Cap, []string{}
		for _, n := range byCap {
			if total >= m.Need && !j.Split {
				break
			}
			// Same engine build only: the sharing protocol changes between builds.
			if n.ID != host.ID && n.CanLend && !n.Lent && n.Inflight == 0 && n.Engine == host.Engine {
				total += n.Cap
				split = append(split, n.ID)
			}
		}
		if total >= m.Need && len(split) > 0 {
			return Choice{ID: host.ID, Name: host.Name, Split: split, OK: true,
				Secs: splitSecs(nodes, host, split, m, j) + loadSecs(m),
				Why:  "shared across " + names(nodes, append([]string{host.ID}, split...))}, true
		}
	}
	return Choice{}, false
}

// splitSecs: layers run one device after another, so times add up in
// proportion to each device's share, plus a network hop per word per device.
func splitSecs(nodes []Status, host Status, split []string, m Model, j Job) float64 {
	members := []Status{host}
	total := float64(host.Cap)
	hop := 0.0
	for _, n := range nodes {
		if slices.Contains(split, n.ID) {
			members = append(members, n)
			total += float64(n.Cap)
			hop += n.RTTms / 1000
		}
	}
	secs := hop * float64(j.Out)
	for _, n := range members {
		part := m
		part.Need = 0 // each part fits on its device's best processor
		part.Name = ""
		pf, _ := speed(n, part)
		secs += workSecs(pf, j) * float64(n.Cap) / total
	}
	return secs
}

func loadSecs(m Model) float64 { return 1 + float64(m.Bytes)/1.5e9 }

func online(nodes []Status, ids []string) bool {
	for _, id := range ids {
		if !slices.ContainsFunc(nodes, func(n Status) bool { return n.ID == id }) {
			return false
		}
	}
	return true
}

func names(nodes []Status, ids []string) string {
	var out []string
	for _, id := range ids {
		for _, n := range nodes {
			if n.ID == id {
				out = append(out, n.Name)
			}
		}
	}
	return strings.Join(out, " + ")
}

func gb(b int64) string { return fmt.Sprintf("%.1f GB", math.Ceil(float64(b)/(1<<30)*10)/10) }

func b2i(b bool) int {
	if b {
		return 1
	}
	return 0
}

// pickModel chooses for callers who don't care: the largest chat model that
// one device can hold, since larger answers better.
func pickModel(nodes []Status, kind string) string {
	best, size := "", int64(-1)
	for _, n := range nodes {
		for _, m := range n.Models {
			if m.Kind == kind && m.Need <= n.Cap && n.Engine != "" && m.Bytes > size {
				best, size = m.Name, m.Bytes
			}
		}
	}
	return best
}

// Typical jobs, used to show what each device is best at.
var archetypes = []struct {
	Key, Label string
	Job        Job
}{
	{"chat", "Write a chat reply", Job{Kind: "chat", In: 150, Out: 400}},
	{"read", "Summarize a long document", Job{Kind: "chat", In: 7000, Out: 150}},
	{"embed", "Index 200 notes for search", Job{Kind: "embedding", In: 200 * 250}},
}

// refModel stands in for a small everyday (3B) chat model so devices can be compared
// before any model is present.
var refModel = Model{Name: "", Kind: "chat", Bytes: 2 << 30, Need: 5 << 29}
var refEmbed = Model{Name: "", Kind: "embedding", Bytes: 300 << 20, Need: 600 << 20}

type Strength struct {
	Key   string             `json:"key"`
	Label string             `json:"label"`
	Secs  map[string]float64 `json:"secs"` // by device ID; -1 when it doesn't fit
	Best  string             `json:"best"`
}

func strengths(nodes []Status) []Strength {
	var out []Strength
	for _, a := range archetypes {
		s := Strength{Key: a.Key, Label: a.Label, Secs: map[string]float64{}}
		m := refModel
		if a.Job.Kind == "embedding" {
			m = refEmbed
		}
		best := math.Inf(1)
		for _, n := range nodes {
			if m.Need > n.Cap {
				s.Secs[n.ID] = -1
				continue
			}
			pf, _ := speed(n, m)
			t := workSecs(pf, a.Job)
			s.Secs[n.ID] = t
			if t < best {
				best, s.Best = t, n.ID
			}
		}
		out = append(out, s)
	}
	return out
}
