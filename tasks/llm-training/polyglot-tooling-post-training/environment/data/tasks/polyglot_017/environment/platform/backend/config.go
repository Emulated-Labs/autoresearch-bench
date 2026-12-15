package backend
// Config is the old service's decoded configuration. Unknown JSON fields are ignored.
type Config struct { Version string `json:"version"`; Offers []string `json:"offers"` }
