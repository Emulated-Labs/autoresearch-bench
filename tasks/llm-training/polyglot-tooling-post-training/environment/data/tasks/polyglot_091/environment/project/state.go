package anchor
import "github.com/google/uuid"
type State int
const ( Pending State = iota; Ready; Archived; Failed )
func NewID() string { return uuid.NewString() }
