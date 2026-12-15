module github.com/aurora-mesh/provider-local

go 1.24

require (
	github.com/aurora-mesh/api v0.0.0
	github.com/cinder-mesh/policy-sdk v0.0.0
)

replace github.com/aurora-mesh/api => ../api
replace github.com/cinder-mesh/policy-sdk => ../policy-sdk
