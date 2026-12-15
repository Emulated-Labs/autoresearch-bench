package api

import (
	localdetail "github.com/aurora-mesh/api/detail"
)

// Components returns the component and its immediate dependencies.
func Components() []string {
 return []string{localdetail.Name(), }
}
