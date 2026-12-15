package policysdk

import (
	localdetail "github.com/cinder-mesh/policy-sdk/detail"
	dep0 "github.com/aurora-mesh/api"
)

// Components returns the component and its immediate dependencies.
func Components() []string {
 return []string{localdetail.Name(), dep0.Components()[0], }
}
