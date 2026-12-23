package main

// Two HTTP surfaces: /peer/* for group members over mutual TLS, and the page
// plus an OpenAI-compatible API for programs on this computer only.

import (
	"context"
	_ "embed"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httputil"
	"net/url"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"
)

//go:embed ui.html
var page []byte

// ---- For other devices ----

func (a *app) peerRoutes() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("GET /peer/status", func(w http.ResponseWriter, r *http.Request) { reply(w, a.status()) })
	mux.HandleFunc("GET /peer/rpc", a.engine.serveLoan)
	mux.HandleFunc("GET /peer/models/{name}", func(w http.ResponseWriter, r *http.Request) {
		_, path, ok := a.engine.models.find(r.PathValue("name"))
		if !ok {
			http.NotFound(w, r)
			return
		}
		http.ServeFile(w, r, path)
	})
	mux.HandleFunc("POST /peer/pull", func(w http.ResponseWriter, r *http.Request) {
		var in struct{ Model, From string }
		if json.NewDecoder(io.LimitReader(r.Body, 4096)).Decode(&in) != nil || !validName(in.Model) {
			fail(w, http.StatusBadRequest, "that model name isn't valid")
			return
		}
		if err := a.pull(in.Model, in.From); err != nil {
			fail(w, http.StatusConflict, err.Error())
			return
		}
		reply(w, map[string]bool{"ok": true})
	})
	mux.HandleFunc("POST /peer/run/", a.runHere)
	return mux
}

// Statuses that mean "ask another device", as opposed to a bad request.
func tryNext(code int) bool {
	return code == http.StatusServiceUnavailable || code == http.StatusBadGateway
}

// runHere does a job on this device's engine.
func (a *app) runHere(w http.ResponseWriter, r *http.Request) {
	model := r.Header.Get("X-Model")
	var split []string
	if s := r.Header.Get("X-Split"); s != "" {
		split = strings.Split(s, ",")
	}
	p, err := a.engine.acquire(r.Context(), model, split)
	if err != nil {
		fail(w, http.StatusServiceUnavailable, err.Error())
		return
	}
	defer a.engine.release(p)
	watch := &speedWatch{}
	proxy := &httputil.ReverseProxy{
		FlushInterval: -1,
		ErrorLog:      quietLog,
		Rewrite: func(pr *httputil.ProxyRequest) {
			pr.SetURL(&url.URL{Scheme: "http", Host: fmt.Sprintf("127.0.0.1:%d", p.port)})
			pr.Out.URL.Path = strings.TrimPrefix(r.URL.Path, "/peer/run")
		},
		ModifyResponse: func(resp *http.Response) error {
			watch.ReadCloser = resp.Body
			resp.Body = watch
			return nil
		},
		ErrorHandler: func(w http.ResponseWriter, _ *http.Request, err error) {
			fail(w, http.StatusBadGateway, "the engine stopped: "+p.log.reason())
		},
	}
	// Deferred because the proxy panics when a reply breaks off midway.
	defer func() {
		if len(split) == 0 { // shared runs say nothing about this device alone
			a.learn(model, watch.speeds())
		}
	}()
	proxy.ServeHTTP(w, r)
}

// speedWatch keeps the end of a reply, where llama.cpp reports its timings.
type speedWatch struct {
	io.ReadCloser
	end []byte
}

func (s *speedWatch) Read(p []byte) (int, error) {
	n, err := s.ReadCloser.Read(p)
	s.end = append(s.end, p[:n]...)
	if len(s.end) > 16384 {
		s.end = slices.Clone(s.end[len(s.end)-8192:])
	}
	return n, err
}

var timing = regexp.MustCompile(`"(prompt_n|prompt_per_second|predicted_n|predicted_per_second)":\s*([\d.]+)`)

func (s *speedWatch) speeds() Perf {
	v := map[string]float64{}
	for _, m := range timing.FindAllSubmatch(s.end, -1) {
		v[string(m[1])], _ = strconv.ParseFloat(string(m[2]), 64)
	}
	var pf Perf
	if v["prompt_n"] >= 64 { // short runs are mostly overhead
		pf.Read = v["prompt_per_second"]
	}
	if v["predicted_n"] >= 16 {
		pf.Write = v["predicted_per_second"]
	}
	return pf
}

func (a *app) learn(model string, got Perf) {
	if got.Read <= 0 && got.Write <= 0 {
		return
	}
	blend := func(old, new float64) float64 {
		if new <= 0 || old <= 0 {
			return max(old, new)
		}
		return old*0.7 + new*0.3
	}
	a.mu.Lock()
	defer a.mu.Unlock()
	old := a.cfg.Perf[model]
	a.cfg.Perf[model] = Perf{blend(old.Read, got.Read), blend(old.Write, got.Write)}
	a.saveLocked()
}

// pull starts copying a model from another member into our models folder.
func (a *app) pull(model, from string) error {
	addr, err := a.mesh.addrOf(from)
	if err != nil {
		return err
	}
	if _, _, have := a.engine.models.find(model); have {
		return errors.New("this device already has " + model)
	}
	a.mu.Lock()
	defer a.mu.Unlock()
	if _, busy := a.pulls[model]; busy {
		return errors.New("already copying " + model)
	}
	a.pulls[model] = 0
	go func() {
		err := a.download(model, addr)
		if err != nil {
			fmt.Println("Copying", model, "failed:", err)
		}
		a.mu.Lock()
		delete(a.pulls, model)
		a.mu.Unlock()
	}()
	return nil
}

func (a *app) download(model, addr string) error {
	resp, err := a.mesh.do(context.Background(), "GET", addr, "/peer/models/"+url.PathEscape(model), nil, nil)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return errors.New(resp.Status)
	}
	dest := filepath.Join(a.engine.models.path, model+".gguf")
	f, err := os.Create(dest + ".part")
	if err != nil {
		return err
	}
	defer os.Remove(dest + ".part") // no-op once renamed
	n, err := io.Copy(f, io.TeeReader(resp.Body, progress(func(done int64) {
		a.mu.Lock()
		a.pulls[model] = float64(done) / float64(max(resp.ContentLength, 1))
		a.mu.Unlock()
	})))
	if err = errors.Join(err, f.Close()); err != nil {
		return err
	}
	if n != resp.ContentLength {
		return errors.New("copy was cut short")
	}
	return os.Rename(dest+".part", dest)
}

func progress(report func(int64)) io.Writer { return &progressWriter{report: report} }

type progressWriter struct {
	n      int64
	report func(int64)
}

func (p *progressWriter) Write(b []byte) (int, error) {
	p.n += int64(len(b))
	p.report(p.n)
	return len(b), nil
}

// ---- For this computer ----

func (a *app) uiRoutes() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("GET /{$}", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/html; charset=utf-8")
		w.Header().Set("Content-Security-Policy", "default-src 'self' 'unsafe-inline'; img-src data:; frame-ancestors 'none'")
		w.Write(page)
	})
	mux.HandleFunc("GET /api/state", a.getState)
	mux.HandleFunc("POST /api/join", a.postJoin)
	mux.HandleFunc("POST /api/add", a.postAdd)
	mux.HandleFunc("POST /api/copy", a.postCopy)
	mux.HandleFunc("POST /api/install", a.postInstall)
	mux.HandleFunc("POST /api/measure", a.postMeasure)
	mux.HandleFunc("GET /v1/models", a.getModels)
	mux.HandleFunc("POST /v1/chat/completions", a.postGenerate)
	mux.HandleFunc("POST /v1/completions", a.postGenerate)
	mux.HandleFunc("POST /v1/embeddings", a.postEmbed)
	return a.localOnly(mux)
}

// localOnly stops other websites open in the browser from using the API,
// directly or by pointing their own domain at 127.0.0.1.
func (a *app) localOnly(h http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		host, _, err := net.SplitHostPort(r.Host)
		origin := r.Header.Get("Origin")
		if err != nil || (host != "localhost" && host != "127.0.0.1") || (origin != "" && origin != "http://"+r.Host) {
			fail(w, http.StatusForbidden, "only this computer can use Potluck's page")
			return
		}
		h.ServeHTTP(w, r)
	})
}

type jobRecord struct {
	At    time.Time `json:"at"`
	Kind  string    `json:"kind"`
	Model string    `json:"model"`
	By    string    `json:"by"`
	Secs  float64   `json:"secs"`
	Error string    `json:"error,omitempty"`
}

func (a *app) record(j jobRecord) {
	a.mu.Lock()
	defer a.mu.Unlock()
	a.jobs = append([]jobRecord{j}, a.jobs[:min(len(a.jobs), 19)]...)
}

func (a *app) getState(w http.ResponseWriter, r *http.Request) {
	nodes := a.nodes()
	type modelView struct {
		Model
		On   []string `json:"on"`
		Plan []Choice `json:"plan"`
	}
	models := []*modelView{}
	for _, n := range nodes {
		for _, m := range n.Models {
			i := slices.IndexFunc(models, func(v *modelView) bool { return v.Name == m.Name })
			if i < 0 {
				j := archetypes[0].Job
				if m.Kind == "embedding" {
					j = archetypes[2].Job
				}
				models = append(models, &modelView{Model: m, Plan: plan(nodes, m, j)})
				i = len(models) - 1
			}
			models[i].On = append(models[i].On, n.ID)
		}
	}
	slices.SortFunc(models, func(a, b *modelView) int { return strings.Compare(a.Name, b.Name) })

	a.mesh.mu.Lock()
	near := []nearby{}
	for _, n := range a.mesh.nearby {
		near = append(near, n)
	}
	code := a.mesh.id.code
	a.mesh.mu.Unlock()
	slices.SortFunc(near, func(a, b nearby) int { return strings.Compare(a.Name, b.Name) })

	a.mu.Lock()
	defer a.mu.Unlock()
	reply(w, map[string]any{
		"self": a.mesh.selfID, "code": code, "nodes": nodes, "nearby": near, "models": models,
		"strengths": strengths(nodes), "jobs": a.jobs, "installing": a.installing, "probed": a.probed,
		"modelsDir": a.engine.models.path, "port": a.uiPort,
	})
}

func (a *app) postJoin(w http.ResponseWriter, r *http.Request) {
	var in struct{ Code string }
	if !read(w, r, &in) {
		return
	}
	if in.Code == "new" {
		in.Code = newCode()
	}
	code, err := parseCode(in.Code)
	if err != nil {
		fail(w, http.StatusBadRequest, err.Error())
		return
	}
	id, err := newIdentity(code)
	if err != nil {
		fail(w, http.StatusInternalServerError, err.Error())
		return
	}
	a.mu.Lock()
	a.cfg.Code = code
	err = a.saveLocked()
	a.mu.Unlock()
	if err != nil {
		fail(w, http.StatusInternalServerError, err.Error())
		return
	}
	a.mesh.join(id)
	reply(w, map[string]string{"code": code})
}

func (a *app) postAdd(w http.ResponseWriter, r *http.Request) {
	var in struct{ Addr string }
	if !read(w, r, &in) {
		return
	}
	addr := strings.TrimSpace(in.Addr)
	if _, _, err := net.SplitHostPort(addr); err != nil {
		addr = net.JoinHostPort(addr, "47801")
	}
	if err := a.mesh.check(addr); err != nil {
		fail(w, http.StatusBadGateway, "Couldn't connect to "+addr+". Check that Potluck is running there with the same join code. ("+err.Error()+")")
		return
	}
	a.mesh.mu.Lock()
	if !slices.Contains(a.mesh.manual, addr) {
		a.mesh.manual = append(a.mesh.manual, addr)
	}
	manual := slices.Clone(a.mesh.manual)
	a.mesh.mu.Unlock()
	a.mu.Lock()
	a.cfg.Addrs = manual
	a.saveLocked()
	a.mu.Unlock()
	reply(w, map[string]bool{"ok": true})
}

func (a *app) postCopy(w http.ResponseWriter, r *http.Request) {
	var in struct{ Model, To string }
	if !read(w, r, &in) {
		return
	}
	for _, n := range a.nodes() {
		if _, has := n.model(in.Model); has && n.ID != in.To {
			addr, err := a.mesh.addrOf(in.To)
			if err != nil {
				fail(w, http.StatusBadGateway, err.Error())
				return
			}
			body, _ := json.Marshal(map[string]string{"model": in.Model, "from": n.ID})
			resp, err := a.mesh.do(r.Context(), "POST", addr, "/peer/pull", body, nil)
			if err != nil {
				fail(w, http.StatusBadGateway, err.Error())
				return
			}
			defer resp.Body.Close()
			w.WriteHeader(resp.StatusCode)
			io.Copy(w, resp.Body)
			return
		}
	}
	fail(w, http.StatusNotFound, "no device online has "+in.Model)
}

func (a *app) postInstall(w http.ResponseWriter, r *http.Request) {
	a.mu.Lock()
	busy := a.installing
	a.installing = true
	a.mu.Unlock()
	if busy {
		fail(w, http.StatusConflict, "already installing")
		return
	}
	dest := filepath.Join(a.dir, "engine")
	err := installEngine(dest)
	var gpus []Proc
	if err == nil {
		gpus = a.engine.locate(dest)
	}
	a.mu.Lock()
	a.installing = false
	if err == nil {
		a.hw.GPUs = gpus
	}
	a.mu.Unlock()
	if err != nil {
		fail(w, http.StatusBadGateway, err.Error())
		return
	}
	reply(w, map[string]bool{"ok": true})
}

// postMeasure runs the same small job on every device that has the model, so
// the scheduler can stop guessing.
func (a *app) postMeasure(w http.ResponseWriter, r *http.Request) {
	var in struct{ Model string }
	if !read(w, r, &in) {
		return
	}
	nodes := a.nodes()
	m, ok := findModel(nodes, in.Model)
	if !ok || m.Kind != "chat" {
		fail(w, http.StatusBadRequest, "pick a chat model to measure")
		return
	}
	body, _ := json.Marshal(map[string]any{
		"prompt":     strconv.FormatInt(time.Now().UnixNano(), 10) + strings.Repeat(" The quick brown fox jumps over the lazy dog.", 50),
		"max_tokens": 64, "ignore_eos": true, "cache_prompt": false,
	})
	type result struct {
		Name  string `json:"name"`
		Error string `json:"error,omitempty"`
	}
	results := []result{}
	var mu sync.Mutex
	var wg sync.WaitGroup
	for _, c := range plan(nodes, m, Job{Kind: "chat", In: 500, Out: 64}) {
		if !c.OK || len(c.Split) > 0 {
			continue
		}
		wg.Go(func() {
			res := result{Name: c.Name}
			resp, err := a.send(r.Context(), c, m.Name, "/v1/completions", body)
			if err != nil {
				res.Error = err.Error()
			} else {
				io.Copy(io.Discard, resp.Body)
				resp.Body.Close()
			}
			mu.Lock()
			results = append(results, res)
			mu.Unlock()
		})
	}
	wg.Wait()
	reply(w, results)
}

func (a *app) getModels(w http.ResponseWriter, r *http.Request) {
	type entry struct {
		ID     string `json:"id"`
		Object string `json:"object"`
		Owner  string `json:"owned_by"`
	}
	list, seen := []entry{}, map[string]bool{}
	for _, n := range a.nodes() {
		for _, m := range n.Models {
			if !seen[m.Name] {
				seen[m.Name] = true
				list = append(list, entry{m.Name, "model", "potluck"})
			}
		}
	}
	reply(w, map[string]any{"object": "list", "data": list})
}

func findModel(nodes []Status, name string) (Model, bool) {
	for _, n := range nodes {
		if m, ok := n.model(name); ok {
			return m, true
		}
	}
	return Model{}, false
}

// resolve finds the requested model, or picks one for "auto".
func resolve(nodes []Status, name, kind string) (Model, error) {
	if name == "" || name == "auto" {
		if name = pickModel(nodes, kind); name == "" {
			return Model{}, fmt.Errorf("no device has %s model ready to run", map[string]string{"chat": "a chat", "embedding": "an embedding"}[kind])
		}
	}
	m, ok := findModel(nodes, name)
	if !ok {
		return m, errors.New("no device online has the model " + name)
	}
	if m.Kind != kind {
		return m, errors.New(name + " is for " + m.Kind + ", not " + kind)
	}
	return m, nil
}

// send hands a job to one device. Errors mean another device should try.
func (a *app) send(ctx context.Context, c Choice, model, path string, body []byte) (*http.Response, error) {
	addr, err := a.mesh.addrOf(c.ID)
	if err != nil {
		return nil, err
	}
	a.mu.Lock()
	a.mine[c.ID]++
	a.mu.Unlock()
	done := sync.OnceFunc(func() {
		a.mu.Lock()
		a.mine[c.ID]--
		a.mu.Unlock()
	})
	resp, err := a.mesh.do(ctx, "POST", addr, "/peer/run"+path, body, map[string]string{"X-Model": model, "X-Split": strings.Join(c.Split, ",")})
	if err != nil {
		done()
		return nil, err
	}
	resp.Body = &closeHook{resp.Body, done}
	if tryNext(resp.StatusCode) {
		defer resp.Body.Close()
		return nil, errors.New(errorText(resp.Body))
	}
	return resp, nil
}

type closeHook struct {
	io.ReadCloser
	hook func()
}

func (c *closeHook) Close() error { c.hook(); return c.ReadCloser.Close() }

func errorText(r io.Reader) string {
	b, _ := io.ReadAll(io.LimitReader(r, 4096))
	var e struct{ Error struct{ Message string } }
	if json.Unmarshal(b, &e) == nil && e.Error.Message != "" {
		return e.Error.Message
	}
	return string(b)
}

func (a *app) jobFrom(r *http.Request, kind string) Job {
	return Job{Kind: kind, Pin: r.Header.Get("X-Potluck-Device"), Split: r.Header.Get("X-Potluck-Split") == "force"}
}

func (a *app) postGenerate(w http.ResponseWriter, r *http.Request) {
	body, err := io.ReadAll(http.MaxBytesReader(w, r.Body, 64<<20))
	if err != nil {
		fail(w, http.StatusRequestEntityTooLarge, err.Error())
		return
	}
	var in struct {
		Model    string          `json:"model"`
		Messages json.RawMessage `json:"messages"`
		Prompt   json.RawMessage `json:"prompt"`
		Max      int             `json:"max_tokens"`
		MaxCompl int             `json:"max_completion_tokens"`
	}
	if err := json.Unmarshal(body, &in); err != nil {
		fail(w, http.StatusBadRequest, "request isn't valid JSON: "+err.Error())
		return
	}
	nodes := a.nodes()
	m, err := resolve(nodes, in.Model, "chat")
	if err != nil {
		fail(w, http.StatusNotFound, err.Error())
		return
	}
	j := a.jobFrom(r, "chat")
	j.In = (len(in.Messages) + len(in.Prompt)) / 4 // about four characters a token
	if j.Out = max(in.Max, in.MaxCompl); j.Out <= 0 {
		j.Out = 300
	}

	start := time.Now()
	var tried []string
	choices := plan(nodes, m, j)
	if len(choices) > 0 && len(choices[0].Split) > 0 {
		// Sharing needs every partner present and an up-to-date view of who
		// already holds what; a two-second-old status isn't good enough.
		nodes = a.countMine(a.mesh.freshNodes())
		choices = plan(nodes, m, j)
	}
	for _, c := range choices {
		if !c.OK {
			tried = append(tried, c.Name+" "+c.Why)
			continue
		}
		resp, err := a.send(r.Context(), c, m.Name, r.URL.Path, body)
		if r.Context().Err() != nil {
			return
		}
		if err != nil {
			tried = append(tried, c.Name+": "+err.Error())
			continue
		}
		defer resp.Body.Close()
		by := c.Name
		if len(c.Split) > 0 {
			by = names(nodes, append([]string{c.ID}, c.Split...))
		}
		w.Header().Set("Content-Type", resp.Header.Get("Content-Type"))
		w.Header().Set("X-Potluck-Device", url.PathEscape(by))
		w.Header().Set("X-Potluck-Why", url.PathEscape(c.Why))
		w.WriteHeader(resp.StatusCode)
		rec := jobRecord{At: start, Kind: "chat", Model: m.Name, By: by}
		if err := stream(w, resp.Body); err != nil && r.Context().Err() == nil {
			rec.Error = "the reply broke off"
		}
		rec.Secs = time.Since(start).Seconds()
		a.record(rec)
		return
	}
	msg := "no device could run " + m.Name + ". " + strings.Join(tried, "; ")
	a.record(jobRecord{At: start, Kind: "chat", Model: m.Name, Error: msg})
	fail(w, http.StatusServiceUnavailable, msg)
}

func stream(w http.ResponseWriter, r io.Reader) error {
	rc, buf := http.NewResponseController(w), make([]byte, 16<<10)
	for {
		n, err := r.Read(buf)
		if n > 0 {
			if _, werr := w.Write(buf[:n]); werr != nil {
				return werr
			}
			rc.Flush()
		}
		if err == io.EOF {
			return nil
		}
		if err != nil {
			return err
		}
	}
}

const embedChunk = 16

// postEmbed splits a batch into chunks that all capable devices work through
// at once. Fast devices simply come back for more, so no speed estimates are
// needed and a device that drops out only costs its current chunk.
func (a *app) postEmbed(w http.ResponseWriter, r *http.Request) {
	var in map[string]json.RawMessage
	r.Body = http.MaxBytesReader(w, r.Body, 64<<20)
	if err := json.NewDecoder(r.Body).Decode(&in); err != nil {
		fail(w, http.StatusBadRequest, "request isn't valid JSON: "+err.Error())
		return
	}
	var name string
	json.Unmarshal(in["model"], &name)
	nodes := a.nodes()
	m, err := resolve(nodes, name, "embedding")
	if err != nil {
		fail(w, http.StatusNotFound, err.Error())
		return
	}
	// A list of strings is a batch; anything else (one string, or one text as
	// token numbers) is a single item.
	var texts []string
	items := []json.RawMessage{in["input"]}
	batch := json.Unmarshal(in["input"], &texts) == nil && len(texts) > 0
	if batch {
		json.Unmarshal(in["input"], &items)
	}

	j := a.jobFrom(r, "embedding")
	j.In = len(in["input"]) / 4
	var able []Choice
	var tried []string
	for _, c := range plan(nodes, m, j) {
		if c.OK {
			able = append(able, c)
		} else {
			tried = append(tried, c.Name+" "+c.Why)
		}
	}

	type row = map[string]json.RawMessage
	var (
		mu     sync.Mutex
		wg     sync.WaitGroup
		out    = make([]row, len(items))
		queue  []int // chunk start positions
		tokens int
		helped []string
		reject error // the request itself is bad; stop everywhere
	)
	for i := 0; i < len(items); i += embedChunk {
		queue = append(queue, i)
	}
	start := time.Now()
	work := func(c Choice) {
		for {
			mu.Lock()
			if len(queue) == 0 || reject != nil {
				mu.Unlock()
				return
			}
			at := queue[0]
			queue = queue[1:]
			mu.Unlock()

			part := make(map[string]json.RawMessage, len(in))
			for k, v := range in {
				part[k] = v
			}
			if batch {
				part["input"], _ = json.Marshal(items[at:min(at+embedChunk, len(items))])
			}
			body, _ := json.Marshal(part)
			var got struct {
				Data  []row
				Usage struct {
					Tokens int `json:"prompt_tokens"`
				}
			}
			resp, err := a.send(r.Context(), c, m.Name, "/v1/embeddings", body)
			if err == nil {
				if resp.StatusCode != http.StatusOK {
					mu.Lock()
					reject = errors.New(errorText(resp.Body))
					mu.Unlock()
					resp.Body.Close()
					return
				}
				err = json.NewDecoder(resp.Body).Decode(&got)
				resp.Body.Close()
			}
			mu.Lock()
			if err == nil && at+len(got.Data) > len(out) {
				err = errors.New("returned too many results")
			}
			if err != nil {
				queue = append(queue, at) // someone else takes it
				tried = append(tried, c.Name+": "+err.Error())
				mu.Unlock()
				return
			}
			for i, d := range got.Data {
				d["index"] = json.RawMessage(strconv.Itoa(at + i))
				out[at+i] = d
			}
			tokens += got.Usage.Tokens
			if !slices.Contains(helped, c.Name) {
				helped = append(helped, c.Name)
			}
			mu.Unlock()
		}
	}
	// Loop: a chunk handed back after the others finished still needs a taker.
	for len(able) > 0 && len(queue) > 0 && reject == nil && r.Context().Err() == nil {
		before := len(tried)
		for _, c := range able[:min(len(able), len(queue))] {
			wg.Go(func() { work(c) })
		}
		wg.Wait()
		if len(tried) > before { // drop devices that failed
			able = slices.DeleteFunc(able, func(c Choice) bool {
				return slices.ContainsFunc(tried[before:], func(t string) bool { return strings.HasPrefix(t, c.Name+": ") })
			})
		}
	}

	rec := jobRecord{At: start, Kind: "embedding", Model: m.Name, By: strings.Join(helped, " + "), Secs: time.Since(start).Seconds()}
	switch {
	case reject != nil:
		rec.Error = reject.Error()
		fail(w, http.StatusBadRequest, rec.Error)
	case len(queue) > 0:
		rec.Error = "no device could run " + m.Name + ". " + strings.Join(tried, "; ")
		fail(w, http.StatusServiceUnavailable, rec.Error)
	default:
		w.Header().Set("X-Potluck-Device", url.PathEscape(rec.By))
		reply(w, map[string]any{"object": "list", "model": m.Name, "data": out,
			"usage": map[string]int{"prompt_tokens": tokens, "total_tokens": tokens}})
	}
	a.record(rec)
}

// ---- Small helpers ----

func reply(w http.ResponseWriter, v any) {
	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(v)
}

// fail uses the OpenAI error shape so existing clients show the message.
func fail(w http.ResponseWriter, code int, msg string) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(code)
	json.NewEncoder(w).Encode(map[string]any{"error": map[string]any{"message": msg, "code": code}})
}

func read(w http.ResponseWriter, r *http.Request, v any) bool {
	if err := json.NewDecoder(http.MaxBytesReader(w, r.Body, 1<<16)).Decode(v); err != nil {
		fail(w, http.StatusBadRequest, "request isn't valid JSON")
		return false
	}
	return true
}
