package events

type Event struct {
 ID string `json:"id"`
 Package string `json:"package"`
 Test string `json:"test"`
 Attempt int `json:"attempt"`
 Shard string `json:"shard"`
 Kind string `json:"kind"`
 Status string `json:"status"`
 Duration int `json:"duration_ms"`
}
