package cli

import (
	localdetail "github.com/aurora-mesh/cli/detail"
	dep0 "github.com/aurora-mesh/api"
	dep1 "github.com/aurora-mesh/control/detail"
)

// Components returns the component and its immediate dependencies.
func Components() []string {
 return []string{localdetail.Name(), dep0.Components()[0], dep1.Name(), }
}
