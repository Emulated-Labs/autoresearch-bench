// mkproxy writes one module version into a GOPROXY=file:// directory tree.
package main

import (
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"golang.org/x/mod/module"
	"golang.org/x/mod/zip"
)

func main() {
	if len(os.Args) != 5 {
		fmt.Fprintln(os.Stderr, "usage: mkproxy proxydir module version dir")
		os.Exit(2)
	}
	proxy, mod, ver, dir := os.Args[1], os.Args[2], os.Args[3], os.Args[4]
	esc, err := module.EscapePath(mod)
	check(err)
	vdir := filepath.Join(proxy, filepath.FromSlash(esc), "@v")
	check(os.MkdirAll(vdir, 0o755))
	gomod, err := os.ReadFile(filepath.Join(dir, "go.mod"))
	check(err)
	check(os.WriteFile(filepath.Join(vdir, ver+".mod"), gomod, 0o644))
	check(os.WriteFile(filepath.Join(vdir, ver+".info"),
		[]byte(fmt.Sprintf("{\"Version\":%q,\"Time\":\"2024-09-02T00:00:00Z\"}\n", ver)), 0o644))
	f, err := os.Create(filepath.Join(vdir, ver+".zip"))
	check(err)
	check(zip.CreateFromDir(f, module.Version{Path: mod, Version: ver}, dir))
	check(f.Close())
	// list
	lp := filepath.Join(vdir, "list")
	old, _ := os.ReadFile(lp)
	set := map[string]bool{ver: true}
	for _, l := range strings.Fields(string(old)) {
		set[l] = true
	}
	var vs []string
	for v := range set {
		vs = append(vs, v)
	}
	sort.Strings(vs)
	check(os.WriteFile(lp, []byte(strings.Join(vs, "\n")+"\n"), 0o644))
}

func check(err error) {
	if err != nil {
		fmt.Fprintln(os.Stderr, "mkproxy:", err)
		os.Exit(1)
	}
}
