package main

// Finding other devices, and proving they belong to the same group.
//
// Everyone holding the join code derives the same Ed25519 key from it. Peers
// talk over mutual TLS and accept only that key, so the code is both the
// password and the encryption. Discovery packets are unauthenticated: all they
// can do is suggest an address to dial.

import (
	"bufio"
	"bytes"
	"context"
	"crypto/ed25519"
	"crypto/hkdf"
	"crypto/rand"
	"crypto/sha256"
	"crypto/tls"
	"crypto/x509"
	"encoding/base32"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math/big"
	"net"
	"net/http"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"
)

const discoveryPort = 47800

var multicastGroup = &net.UDPAddr{IP: net.IPv4(239, 77, 80, 84), Port: discoveryPort}

type identity struct {
	code string
	cert tls.Certificate
	pub  ed25519.PublicKey
	tag  string // public group ID, safe to broadcast
}

// newCode returns 80 random bits. It must stay this long: anyone who can reach
// the port sees the public key and could test guesses offline.
func newCode() string {
	b := make([]byte, 10)
	rand.Read(b)
	return formatCode(base32.StdEncoding.EncodeToString(b))
}

func formatCode(s string) string {
	return s[:4] + "-" + s[4:8] + "-" + s[8:12] + "-" + s[12:]
}

func parseCode(s string) (string, error) {
	s = strings.ToUpper(strings.NewReplacer("-", "", " ", "").Replace(s))
	if b, err := base32.StdEncoding.DecodeString(s); err != nil || len(b) != 10 {
		return "", errors.New("a join code is 16 letters and digits, like ABCD-EFGH-2345-WXYZ")
	}
	return formatCode(s), nil
}

func newIdentity(code string) (*identity, error) {
	seed, err := hkdf.Key(sha256.New, []byte(code), nil, "potluck tls v1", ed25519.SeedSize)
	if err != nil {
		return nil, err
	}
	key := ed25519.NewKeyFromSeed(seed)
	pub := key.Public().(ed25519.PublicKey)
	// Fixed, wide validity: home devices often have wrong clocks, and trust
	// comes from the key rather than the dates.
	tmpl := &x509.Certificate{
		SerialNumber: big.NewInt(1),
		NotBefore:    time.Date(2020, 1, 1, 0, 0, 0, 0, time.UTC),
		NotAfter:     time.Date(2100, 1, 1, 0, 0, 0, 0, time.UTC),
	}
	der, err := x509.CreateCertificate(rand.Reader, tmpl, tmpl, pub, key)
	if err != nil {
		return nil, err
	}
	sum := sha256.Sum256(pub)
	return &identity{code: code, pub: pub, tag: hex.EncodeToString(sum[:8]),
		cert: tls.Certificate{Certificate: [][]byte{der}, PrivateKey: key}}, nil
}

func (id *identity) verify(cs *tls.ConnectionState) error {
	if cs != nil && len(cs.PeerCertificates) > 0 {
		if pub, ok := cs.PeerCertificates[0].PublicKey.(ed25519.PublicKey); ok && pub.Equal(id.pub) {
			return nil
		}
	}
	return errors.New("device is not in this group")
}

func (id *identity) tlsConfig() *tls.Config {
	return &tls.Config{
		MinVersion:         tls.VersionTLS13,
		Certificates:       []tls.Certificate{id.cert},
		ClientAuth:         tls.RequireAnyClientCert,
		InsecureSkipVerify: true, // replaced by the exact key check below
		VerifyConnection:   func(cs tls.ConnectionState) error { return id.verify(&cs) },
	}
}

type beacon struct {
	App  string `json:"app"`
	ID   string `json:"id"`
	Name string `json:"name"`
	Tag  string `json:"tag"`
	Port int    `json:"port"`
}

type nearby struct {
	Name string `json:"name"`
	Addr string `json:"addr"`
	seen time.Time
}

type peer struct {
	Status
	addr   string
	rtt    time.Duration
	lastOK time.Time
}

type mesh struct {
	selfID, name string
	port         int
	status       func() Status

	mu     sync.Mutex
	id     *identity
	manual []string             // typed in by the user, never expire
	addrs  map[string]time.Time // everywhere a group member might be
	peers  map[string]*peer     // verified members, by device ID
	nearby map[string]nearby    // devices running Potluck in another group
	client *http.Client
}

func newMesh(selfID, name string, port int, id *identity, manual []string) *mesh {
	m := &mesh{selfID: selfID, name: name, port: port, id: id, manual: manual,
		addrs: map[string]time.Time{}, peers: map[string]*peer{}, nearby: map[string]nearby{}}
	m.client = &http.Client{Transport: &http.Transport{
		DialTLSContext:      func(ctx context.Context, _, addr string) (net.Conn, error) { return m.dial(ctx, addr) },
		MaxIdleConnsPerHost: 16,
		IdleConnTimeout:     time.Minute,
	}}
	return m
}

func (m *mesh) identity() *identity { m.mu.Lock(); defer m.mu.Unlock(); return m.id }

func (m *mesh) dial(ctx context.Context, addr string) (net.Conn, error) {
	d := tls.Dialer{NetDialer: &net.Dialer{Timeout: 4 * time.Second}, Config: m.identity().tlsConfig()}
	return d.DialContext(ctx, "tcp", addr)
}

func (m *mesh) join(id *identity) {
	m.mu.Lock()
	m.id = id
	m.peers, m.nearby, m.addrs = map[string]*peer{}, map[string]nearby{}, map[string]time.Time{}
	m.mu.Unlock()
	m.client.CloseIdleConnections()
}

// listen serves h to group members only.
func (m *mesh) listen(h http.Handler) error {
	ln, err := net.Listen("tcp", fmt.Sprintf(":%d", m.port))
	if err != nil {
		return err
	}
	cfg := &tls.Config{GetConfigForClient: func(*tls.ClientHelloInfo) (*tls.Config, error) {
		return m.identity().tlsConfig(), nil
	}}
	srv := &http.Server{ReadHeaderTimeout: 10 * time.Second, Handler: http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		// Checked again per request so connections opened before a group
		// change stop working after it.
		if m.identity().verify(r.TLS) != nil {
			http.Error(w, "device is not in this group", http.StatusForbidden)
			return
		}
		h.ServeHTTP(w, r)
	}), ErrorLog: quietLog}
	go srv.Serve(tls.NewListener(ln, cfg))
	return nil
}

func (m *mesh) run() {
	go m.receiveBeacons()
	for {
		m.sendBeacons()
		m.poll()
		time.Sleep(2 * time.Second)
	}
}

func (m *mesh) receiveBeacons() {
	conn, err := net.ListenMulticastUDP("udp4", nil, multicastGroup)
	if err != nil {
		fmt.Println("Automatic discovery is off, add devices by address instead:", err)
		return
	}
	buf := make([]byte, 1024)
	for {
		n, from, err := conn.ReadFromUDP(buf)
		if err != nil {
			time.Sleep(time.Second)
			continue
		}
		var b beacon
		if json.Unmarshal(buf[:n], &b) != nil || b.App != "potluck" || b.ID == m.selfID || b.Port < 1 || b.Port > 65535 {
			continue
		}
		m.heard(b, net.JoinHostPort(from.IP.String(), strconv.Itoa(b.Port)))
	}
}

func (m *mesh) heard(b beacon, addr string) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if b.Tag == m.id.tag {
		m.addrs[addr] = time.Now()
		delete(m.nearby, b.ID)
	} else if _, known := m.nearby[b.ID]; known || len(m.nearby) < 50 { // cap: packets are untrusted
		m.nearby[b.ID] = nearby{Name: clip(b.Name, 40), Addr: addr, seen: time.Now()}
	}
}

func (m *mesh) sendBeacons() {
	msg, _ := json.Marshal(beacon{"potluck", m.selfID, clip(m.name, 40), m.identity().tag, m.port})
	ifaces, _ := net.Interfaces()
	for _, ifc := range ifaces {
		if ifc.Flags&net.FlagUp == 0 || ifc.Flags&(net.FlagBroadcast|net.FlagMulticast) == 0 {
			continue
		}
		addrs, _ := ifc.Addrs()
		for _, a := range addrs {
			ipn, ok := a.(*net.IPNet)
			if !ok || ipn.IP.To4() == nil {
				continue
			}
			conn, err := net.ListenUDP("udp4", &net.UDPAddr{IP: ipn.IP})
			if err != nil {
				continue
			}
			// Both, because plenty of Wi-Fi routers drop one or the other.
			conn.WriteToUDP(msg, multicastGroup)
			conn.WriteToUDP(msg, &net.UDPAddr{IP: broadcastAddr(ipn), Port: discoveryPort})
			conn.Close()
		}
	}
}

func broadcastAddr(n *net.IPNet) net.IP {
	ip, out := n.IP.To4(), make(net.IP, 4)
	mask := n.Mask[len(n.Mask)-4:]
	for i := range out {
		out[i] = ip[i] | ^mask[i]
	}
	return out
}

func (m *mesh) poll() {
	m.mu.Lock()
	for _, a := range m.manual {
		m.addrs[a] = time.Now()
	}
	var addrs []string
	for a, seen := range m.addrs {
		if time.Since(seen) > time.Minute {
			delete(m.addrs, a)
		} else {
			addrs = append(addrs, a)
		}
	}
	for id, n := range m.nearby {
		if time.Since(n.seen) > 15*time.Second {
			delete(m.nearby, id)
		}
	}
	m.mu.Unlock()

	var wg sync.WaitGroup
	for _, a := range addrs {
		wg.Go(func() { m.check(a) })
	}
	wg.Wait()

	m.mu.Lock()
	for id, p := range m.peers {
		if time.Since(p.lastOK) > 10*time.Second {
			delete(m.peers, id)
		}
	}
	m.mu.Unlock()
}

// check asks addr for its status and records it as a member.
func (m *mesh) check(addr string) error {
	id := m.identity()
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	start := time.Now()
	resp, err := m.do(ctx, "GET", addr, "/peer/status", nil, nil)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	var st Status
	if err := json.NewDecoder(io.LimitReader(resp.Body, 4<<20)).Decode(&st); err != nil {
		return err
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.id != id || st.ID == "" { // group changed while we were asking
		return errors.New("group changed")
	}
	if st.ID == m.selfID {
		return errors.New("that address is this device")
	}
	m.addrs[addr] = time.Now()
	m.peers[st.ID] = &peer{Status: st, addr: addr, rtt: time.Since(start), lastOK: time.Now()}
	// Members introduce each other, so one working address is enough on
	// networks that block discovery.
	for _, a := range st.Peers {
		if _, ok := m.addrs[a]; !ok && len(m.addrs) < 256 {
			m.addrs[a] = time.Now()
		}
	}
	return nil
}

func (m *mesh) peerAddrs() []string {
	m.mu.Lock()
	defer m.mu.Unlock()
	out := []string{}
	for _, p := range m.peers {
		out = append(out, p.addr)
	}
	slices.Sort(out)
	return out
}

// nodes returns every online device, this one first.
func (m *mesh) nodes() []Status {
	self := m.status()
	m.mu.Lock()
	defer m.mu.Unlock()
	out := []Status{}
	for _, p := range m.peers {
		st := p.Status
		st.RTTms = float64(p.rtt.Microseconds()) / 1000
		out = append(out, st)
	}
	slices.SortFunc(out, func(a, b Status) int { return strings.Compare(a.Name+a.ID, b.Name+b.ID) })
	return append([]Status{self}, out...)
}

// freshNodes asks everyone right now and leaves out whoever doesn't answer.
func (m *mesh) freshNodes() []Status {
	start := time.Now()
	m.poll()
	nodes := m.nodes()
	m.mu.Lock()
	defer m.mu.Unlock()
	return slices.DeleteFunc(nodes, func(n Status) bool {
		p := m.peers[n.ID]
		return n.ID != m.selfID && (p == nil || p.lastOK.Before(start))
	})
}

func (m *mesh) addrOf(id string) (string, error) {
	if id == m.selfID {
		return fmt.Sprintf("127.0.0.1:%d", m.port), nil
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if p := m.peers[id]; p != nil {
		return p.addr, nil
	}
	return "", errors.New("that device is offline")
}

// do sends one request to a group member. This device is reached the same way
// as any other, so there is a single code path.
func (m *mesh) do(ctx context.Context, method, addr, path string, body []byte, hdr map[string]string) (*http.Response, error) {
	req, err := http.NewRequestWithContext(ctx, method, "https://"+addr+path, bytes.NewReader(body))
	if err != nil {
		return nil, err
	}
	if body != nil {
		req.Header.Set("Content-Type", "application/json")
	}
	for k, v := range hdr {
		req.Header.Set(k, v)
	}
	return m.client.Do(req)
}

// tunnel opens a raw encrypted stream to a member's model-splitting worker.
func (m *mesh) tunnel(ctx context.Context, id, lease string) (net.Conn, io.Reader, error) {
	addr, err := m.addrOf(id)
	if err != nil {
		return nil, nil, err
	}
	conn, err := m.dial(ctx, addr)
	if err != nil {
		return nil, nil, err
	}
	req, _ := http.NewRequest("GET", "https://"+addr+"/peer/rpc", nil)
	req.Header.Set("Connection", "Upgrade")
	req.Header.Set("Upgrade", "potluck-rpc")
	req.Header.Set("X-Lease", lease)
	br := bufio.NewReader(conn)
	conn.SetDeadline(time.Now().Add(40 * time.Second)) // worker may need to start
	if err = req.Write(conn); err == nil {
		var resp *http.Response
		if resp, err = http.ReadResponse(br, req); err == nil && resp.StatusCode != http.StatusSwitchingProtocols {
			msg, _ := io.ReadAll(io.LimitReader(resp.Body, 500))
			err = errors.New(strings.TrimSpace(string(msg)))
		}
	}
	if err != nil {
		conn.Close()
		return nil, nil, err
	}
	conn.SetDeadline(time.Time{})
	return conn, br, nil
}

// splice joins two streams until either side closes.
func splice(a net.Conn, ar io.Reader, b net.Conn, br io.Reader) {
	done := make(chan struct{}, 2)
	go func() { io.Copy(a, br); done <- struct{}{} }()
	go func() { io.Copy(b, ar); done <- struct{}{} }()
	<-done
	a.Close()
	b.Close()
	<-done
}

func clip(s string, n int) string {
	if r := []rune(s); len(r) > n {
		return string(r[:n])
	}
	return s
}
