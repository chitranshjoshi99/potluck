package main

// Downloads the AI engine, only when the user clicks Install. Every device
// gets the same pinned build, which model sharing depends on.

import (
	"archive/tar"
	"archive/zip"
	"compress/gzip"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"path"
	"path/filepath"
	"runtime"
	"strings"
)

const engineBuild = "b13368"

// Vulkan builds cover NVIDIA, AMD and Intel GPUs, and fall back to the CPU.
// To update: change the build and copy the digests from the GitHub release.
var engineFiles = map[string]struct{ file, sha string }{
	"darwin/arm64":  {"macos-arm64.tar.gz", "615d610946ca893197d29d6fe4fced29db4a65aafc06c6883617902cdf8b066c"},
	"linux/amd64":   {"ubuntu-vulkan-x64.tar.gz", "cf3808175fe69d93f2b5283a9585638603cb61a7b4e6bb7e03fc2f8994ebddd5"},
	"linux/arm64":   {"ubuntu-vulkan-arm64.tar.gz", "fc115b1915440b027e787cbeb323afca71c79f461ac3e264f0df744b0c4f31be"},
	"windows/amd64": {"win-vulkan-x64.zip", "77549767d85ad0fa04d8c5823394baad7b24ee032e2f444b065c65d51e125a07"},
	"windows/arm64": {"win-vulkan-arm64.zip", "2ec662c8493b390b331fd7ac5162a7841f8c41555422f30767326817c0947400"},
}

func installEngine(dest string) error {
	f, ok := engineFiles[runtime.GOOS+"/"+runtime.GOARCH]
	if !ok {
		return fmt.Errorf("no ready-made engine for %s/%s, install llama.cpp yourself and restart", runtime.GOOS, runtime.GOARCH)
	}
	resp, err := http.Get("https://github.com/ggml-org/llama.cpp/releases/download/" + engineBuild + "/llama-" + engineBuild + "-bin-" + f.file)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return errors.New("engine download failed: " + resp.Status)
	}
	tmp, err := os.CreateTemp("", "potluck-engine-*")
	if err != nil {
		return err
	}
	defer os.Remove(tmp.Name())
	defer tmp.Close()
	h := sha256.New()
	if _, err := io.Copy(io.MultiWriter(tmp, h), resp.Body); err != nil {
		return err
	}
	if hex.EncodeToString(h.Sum(nil)) != f.sha {
		return errors.New("engine download doesn't match its published checksum, not installing it")
	}
	return unpack(tmp, strings.HasSuffix(f.file, ".zip"), dest)
}

// unpack flattens the archive into dest, then moves it into place whole.
func unpack(f *os.File, isZip bool, dest string) error {
	part := dest + ".part"
	os.RemoveAll(part)
	if err := os.MkdirAll(part, 0o755); err != nil {
		return err
	}
	save := func(name string, r io.Reader) error {
		out, err := os.OpenFile(filepath.Join(part, path.Base(name)), os.O_CREATE|os.O_WRONLY|os.O_TRUNC, 0o755)
		if err != nil {
			return err
		}
		_, err = io.Copy(out, r)
		return errors.Join(err, out.Close())
	}
	if isZip {
		fi, err := f.Stat()
		if err != nil {
			return err
		}
		zr, err := zip.NewReader(f, fi.Size())
		if err != nil {
			return err
		}
		for _, e := range zr.File {
			if e.FileInfo().IsDir() {
				continue
			}
			r, err := e.Open()
			if err != nil {
				return err
			}
			err = save(e.Name, r)
			r.Close()
			if err != nil {
				return err
			}
		}
	} else {
		if _, err := f.Seek(0, io.SeekStart); err != nil {
			return err
		}
		gz, err := gzip.NewReader(f)
		if err != nil {
			return err
		}
		tr := tar.NewReader(gz)
		for {
			e, err := tr.Next()
			if err == io.EOF {
				break
			}
			if err != nil {
				return err
			}
			switch e.Typeflag {
			case tar.TypeReg:
				err = save(e.Name, tr)
			case tar.TypeSymlink: // library version aliases, always siblings
				err = os.Symlink(path.Base(e.Linkname), filepath.Join(part, path.Base(e.Name)))
			}
			if err != nil {
				return err
			}
		}
	}
	os.RemoveAll(dest)
	return os.Rename(part, dest)
}
