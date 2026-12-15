package providercloud

import (
	localdetail "github.com/aurora-mesh/provider-cloud/detail"
	dep0 "github.com/aurora-mesh/api"
	dep1 "github.com/aurora-mesh/policy-sdk/detail"
	dep2 "github.com/aurora-mesh/control"
)

// Components returns the component and its immediate dependencies.
func Components() []string {
 return []string{localdetail.Name(), dep0.Components()[0], dep1.Name(), dep2.Components()[0], }
}
