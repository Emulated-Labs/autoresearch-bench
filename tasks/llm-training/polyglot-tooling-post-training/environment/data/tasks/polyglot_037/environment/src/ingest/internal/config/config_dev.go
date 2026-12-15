//go:build !prod

package config

import "github.com/google/uuid"

func Load() Config {
	return Config{Backend: "memory", Instance: "dev-" + uuid.NewString(), Workers: 1}
}
