package worker
type Item struct { ID string `json:"id"`; Namespace string `json:"namespace"`; Page int `json:"page"`; Status string `json:"status"`; Label *string `json:"label,omitempty"` }
