package sdk
import "fmt"
type Finding struct { Resource, Status string }
func (f Finding) String() string { return fmt.Sprintf("%s: %s", f.Resource, f.Status) }
