package sdk
import "testing"
func TestHeader(t *testing.T) { if Header() != "wire-v1" { t.Fatal(Header()) } }
