package examples

import (
	localdetail "github.com/aurora-mesh/examples/detail"
	dep0 "github.com/aurora-mesh/policy-sdk"
	dep1 "github.com/aurora-mesh/provider-cloud/detail"
	dep2 "github.com/aurora-mesh/provider-local"
)

// Components returns the component and its immediate dependencies.
func Components() []string {
 return []string{localdetail.Name(), dep0.Components()[0], dep1.Name(), dep2.Components()[0], }
}
