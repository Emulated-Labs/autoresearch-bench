//go:build prod

package config

func Load() Config {
	return Config{Backend: "wal", Location: "/var/lib/evtflow", Instance: "prod", Workers: 8}
}
