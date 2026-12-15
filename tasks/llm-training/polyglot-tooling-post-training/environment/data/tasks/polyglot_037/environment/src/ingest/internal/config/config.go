// Package config resolves the daemon configuration.
package config

type Config struct {
	Backend  string
	Location string
	Instance string
	Workers  int
}
